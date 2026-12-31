//! Port of `Khymics.Decompiler/Structuring/StructuredPivotSwitchMergePass.cs` (795 lines):
//! 把同一选择子上、被关系枢轴劈开的两张 `switch` 合成一张。
//!
//! 编译器（clang / il2cpp，Unity 2020–6000 都是这套）对稀疏
//! `switch (c)` 生成二分树：`if (c <= P) switch; else switch`。
//! 两侧 case 不重叠、且各自落在枢轴对应半区间时，源码就是一张
//! `switch`。else 侧常带汇合临时量
//! `t = …; 共享尾; x = t`——那是 SSA phi，不是第二份控制流；
//! 先折回 `x` 再比 default。区间叶子（两侧 default 不同）不动。
//! 不绑脚本、不写关系模式。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_jump_scopes::FreeJumps;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredPivotSwitchMergePass : IStructuredResugaringPass`。
pub struct StructuredPivotSwitchMergePass;

/// 关系枢轴：选择子、关系运算符、界、是否有无符号比较。
struct Pivot {
    selector: Arc<SemanticExpression>,
    operator: String,
    bound: i64,
    unsigned: bool,
}

impl IStructuredResugaringPass for StructuredPivotSwitchMergePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl StructuredPivotSwitchMergePass {
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(Self::rewrite_nested)
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_if(conditional: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return conditional.clone();
        };
        let rewritten = StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(Self::rewrite_block(then)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
            evidence: evidence.clone(),
        };
        Self::try_merge(&rewritten).unwrap_or(rewritten)
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If { .. } => Self::rewrite_if(statement),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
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
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default)),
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
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn try_merge(conditional: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence,
        } = conditional
        else {
            return None;
        };
        let pivot = Self::try_pivot(condition)?;

        let (then_prefix, then_switch, then_suffix) = Self::try_split_arm(then)?;
        let (else_prefix, else_switch, else_suffix) = Self::try_split_arm(otherwise)?;

        if switch_cases_of(&then_switch).is_empty() || switch_cases_of(&else_switch).is_empty() {
            return None;
        }

        if !Self::same_selector(
            &Self::peel(&pivot.selector),
            &Self::peel(switch_selector_of(&then_switch)),
        ) || !Self::same_selector(
            &Self::peel(&pivot.selector),
            &Self::peel(switch_selector_of(&else_switch)),
        ) {
            return None;
        }

        let (clean, dirty, suffix, prefix) = Self::try_arrange_arms(
            &then_prefix,
            &then_switch,
            &then_suffix,
            &else_prefix,
            &else_switch,
            &else_suffix,
        )?;

        let then_values = Self::try_case_values(&then_switch)?;
        let else_values = Self::try_case_values(&else_switch)?;

        if then_values.intersection(&else_values).next().is_some() {
            return None;
        }

        if then_values
            .iter()
            .any(|value| !Self::satisfies(*value, &pivot.operator, pivot.bound, pivot.unsigned))
        {
            return None;
        }

        if else_values
            .iter()
            .any(|value| Self::satisfies(*value, &pivot.operator, pivot.bound, pivot.unsigned))
        {
            return None;
        }

        if !statements_of(&suffix).is_empty()
            && (switch_cases_of(&dirty)
                .iter()
                .any(|item| Self::has_internal_break(case_body_of(item)))
                || Self::has_internal_break(switch_default_of(&dirty)))
        {
            return None;
        }

        let folded_cases: Vec<StructuredStatement> = switch_cases_of(&dirty)
            .iter()
            .map(|item| {
                make_case_with_body(
                    item,
                    Self::fold_copies(&Self::concat(case_body_of(item), &suffix)),
                )
            })
            .collect();

        let folded_default = Self::fold_copies(&Self::concat(switch_default_of(&dirty), &suffix));
        if !Self::same_bare(switch_default_of(&clean), &folded_default) {
            return None;
        }

        let temps = Self::prefix_locals(&prefix);
        let proposed = Self::build_switch(
            switch_selector_of(&clean).clone(),
            switch_cases_of(&clean),
            &folded_cases,
            switch_default_of(&clean).clone(),
            evidence,
        );
        if temps.iter().any(|id| Self::mentions_local(&proposed, *id)) {
            return None;
        }

        Some(proposed)
    }

    fn build_switch(
        selector: Arc<SemanticExpression>,
        left: &[StructuredStatement],
        right: &[StructuredStatement],
        fallback: StructuredStatement,
        evidence: &EvidenceSet,
    ) -> StructuredStatement {
        let mut groups: Vec<(Vec<SemanticExpression>, StructuredStatement, EvidenceSet)> =
            Vec::new();
        // 左侧原样、右侧先收尾（C# `right.Select(arm => arm with { Body = Terminate(arm.Body) })`）。
        let mut combined: Vec<StructuredStatement> = left.to_vec();
        for arm in right.iter() {
            combined.push(make_case_with_body(arm, Self::terminate(case_body_of(arm))));
        }
        for item in combined.iter() {
            if let Some(group) = groups
                .iter_mut()
                .find(|group| Self::same_bare(&group.1, case_body_of(item)))
            {
                group.0.extend(case_matches_of(item).iter().cloned());
                continue;
            }
            groups.push((
                case_matches_of(item).to_vec(),
                case_body_of(item).clone(),
                case_evidence_of(item).clone(),
            ));
        }

        StructuredStatement::Switch {
            selector,
            cases: Arc::from(
                groups
                    .into_iter()
                    .map(
                        |(matches, body, case_evidence)| StructuredStatement::SwitchCase {
                            matches: Arc::from(matches),
                            body: Box::new(body),
                            evidence: case_evidence,
                            includes_default: false,
                        },
                    )
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(fallback),
            evidence: evidence.clone(),
        }
    }

    fn try_arrange_arms(
        then_prefix: &[StructuredStatement],
        then_switch: &StructuredStatement,
        then_suffix: &[StructuredStatement],
        else_prefix: &[StructuredStatement],
        else_switch: &StructuredStatement,
        else_suffix: &[StructuredStatement],
    ) -> Option<(
        StructuredStatement,
        StructuredStatement,
        StructuredStatement,
        Vec<StructuredStatement>,
    )> {
        let then_clean = then_prefix.is_empty() && then_suffix.is_empty();
        let else_clean = else_prefix.is_empty() && else_suffix.is_empty();
        if then_clean && Self::is_phi_prefix(else_prefix) {
            return Some((
                then_switch.clone(),
                else_switch.clone(),
                StructuredStatementFactory::block(else_suffix.to_vec()),
                else_prefix.to_vec(),
            ));
        }

        if else_clean && Self::is_phi_prefix(then_prefix) {
            return Some((
                else_switch.clone(),
                then_switch.clone(),
                StructuredStatementFactory::block(then_suffix.to_vec()),
                then_prefix.to_vec(),
            ));
        }

        None
    }

    fn try_split_arm(
        arm: &StructuredStatement,
    ) -> Option<(
        Vec<StructuredStatement>,
        StructuredStatement,
        Vec<StructuredStatement>,
    )> {
        let flattened = StructuredBlocks::flatten(arm);
        let flattened_statements = statements_of(&flattened);
        let mut index: Option<usize> = None;
        for (i, statement) in flattened_statements.iter().enumerate() {
            if !matches!(statement, StructuredStatement::Switch { .. }) {
                continue;
            }

            if index.is_some() {
                return None;
            }

            index = Some(i);
        }

        let index = index?;
        let selection = flattened_statements[index].clone();
        let prefix: Vec<StructuredStatement> = flattened_statements[..index].to_vec();
        let suffix: Vec<StructuredStatement> = flattened_statements[(index + 1)..].to_vec();
        Some((prefix, selection, suffix))
    }

    fn is_phi_prefix(prefix: &[StructuredStatement]) -> bool {
        for statement in prefix {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = statement
            else {
                return false;
            };
            if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                || !Self::is_phi_initializer(value)
            {
                return false;
            }
        }

        true
    }

    fn is_phi_initializer(value: &Arc<SemanticExpression>) -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized")
        ) || SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(value))
            .is_some_and(|bits| bits == 0)
    }

    fn prefix_locals(prefix: &[StructuredStatement]) -> Vec<i32> {
        let mut locals: Vec<i32> = Vec::new();
        for statement in prefix {
            if let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } = statement
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                locals.push(*id);
            }
        }

        locals
    }

    fn try_case_values(selection: &StructuredStatement) -> Option<HashSet<i64>> {
        let mut values: HashSet<i64> = HashSet::new();
        for item in switch_cases_of(selection) {
            for matched in case_matches_of(item).iter() {
                let value = Self::try_constant(&Arc::new(matched.clone()))?;
                if !values.insert(value) {
                    return None;
                }
            }
        }

        Some(values)
    }

    fn try_pivot(condition: &Arc<SemanticExpression>) -> Option<Pivot> {
        let (condition, negated) = Self::unwrap_not(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "<" | "<="
                | ">"
                | ">="
                | "lt"
                | "le"
                | "gt"
                | "ge"
                | "cmp.lt"
                | "cmp.le"
                | "cmp.gt"
                | "cmp.ge"
        ) {
            return None;
        }

        let unsigned = matches!(
            &left.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) || matches!(
            &right.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        );
        let op = Self::canonical_relation(operator);
        if let Some(bound) = Self::try_constant(right)
            && Self::is_switch_selector(left)
        {
            return Some(Pivot {
                selector: left.clone(),
                operator: if negated {
                    Self::inverse_relation(op).to_string()
                } else {
                    op.to_string()
                },
                bound,
                unsigned,
            });
        }

        if let Some(bound) = Self::try_constant(left)
            && Self::is_switch_selector(right)
        {
            // 常量在左侧（如 `5 < x` 等价于 `x > 5`）必须做镜像翻转，绝不能做逻辑取反（`InverseRelation("<")` 会错成 `>=`）！
            let mirrored = Self::mirror_relation(op);
            return Some(Pivot {
                selector: right.clone(),
                operator: if negated {
                    Self::inverse_relation(mirrored).to_string()
                } else {
                    mirrored.to_string()
                },
                bound,
                unsigned,
            });
        }

        None
    }

    fn canonical_relation(op: &str) -> &str {
        match op {
            "lt" | "cmp.lt" => "<",
            "le" | "cmp.le" => "<=",
            "gt" | "cmp.gt" => ">",
            "ge" | "cmp.ge" => ">=",
            _ => op,
        }
    }

    fn mirror_relation(op: &str) -> &str {
        match op {
            "<" => ">",
            "<=" => ">=",
            ">" => "<",
            ">=" => "<=",
            _ => op,
        }
    }

    fn inverse_relation(op: &str) -> &str {
        match op {
            "<" => ">=",
            "<=" => ">",
            ">" => "<=",
            ">=" => "<",
            _ => op,
        }
    }

    fn satisfies(value: i64, operator: &str, bound: i64, unsigned: bool) -> bool {
        match operator {
            "<" => {
                if unsigned {
                    (value as u64) < (bound as u64)
                } else {
                    value < bound
                }
            }
            "<=" => {
                if unsigned {
                    (value as u64) <= (bound as u64)
                } else {
                    value <= bound
                }
            }
            ">" => {
                if unsigned {
                    (value as u64) > (bound as u64)
                } else {
                    value > bound
                }
            }
            ">=" => {
                if unsigned {
                    (value as u64) >= (bound as u64)
                } else {
                    value >= bound
                }
            }
            _ => false,
        }
    }

    fn has_internal_break(body: &StructuredStatement) -> bool {
        FreeJumps::of(&Self::bare(body)).break_
    }

    fn is_switch_selector(expression: &Arc<SemanticExpression>) -> bool {
        let peeled = Self::peel(expression);
        matches!(
            peeled.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) || matches!(&peeled.kind, SemanticExpressionKind::Call { .. })
            && (KnownPureCalls::is_pure(&peeled) || InlinedAccessorPurity::is_pure_load(&peeled))
    }

    fn unwrap_not(condition: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, bool) {
        let mut negated = false;
        let mut current = condition.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "!" {
                break;
            }
            negated = !negated;
            current = operand.clone();
        }

        (current, negated)
    }

    fn try_constant(expression: &Arc<SemanticExpression>) -> Option<i64> {
        SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(expression))
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let current = IntegerWidthMasks::peel_widening(expression);
        IntegerWidthMasks::try_peel(&current, None).unwrap_or(current)
    }

    fn same_selector(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&Self::peel(left).kind, &Self::peel(right).kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key.name == b_key.name
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_selector(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Call {
                    display_name: a_name,
                    receiver: a_receiver,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: b_name,
                    receiver: b_receiver,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_name == b_name
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_selector(a, b),
                        _ => false,
                    }
                    && a_args.len() == b_args.len()
                    && a_args.iter().zip(b_args.iter()).all(|(a, b)| {
                        Self::same_selector(&Arc::new(a.clone()), &Arc::new(b.clone()))
                    })
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: a_array,
                    index: a_index,
                    second: a_second,
                    extra_indices: a_extra,
                },
                SemanticExpressionKind::ArrayElement {
                    array: b_array,
                    index: b_index,
                    second: b_second,
                    extra_indices: b_extra,
                },
            ) => {
                Self::same_selector(a_array, b_array)
                    && Self::same_selector(a_index, b_index)
                    && match (a_second, b_second) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_selector(a, b),
                        _ => false,
                    }
                    && if a_extra.is_empty() {
                        b_extra.is_empty()
                    } else {
                        !b_extra.is_empty()
                            && a_extra.len() == b_extra.len()
                            && a_extra.iter().zip(b_extra.iter()).all(|(a, b)| {
                                Self::same_selector(&Arc::new(a.clone()), &Arc::new(b.clone()))
                            })
                    }
            }
            _ => false,
        }
    }

    fn concat(left: &StructuredStatement, right: &StructuredStatement) -> StructuredStatement {
        let mut statements = statements_of(&Self::bare(left)).to_vec();
        statements.extend(statements_of(&Self::bare(right)).iter().cloned());
        StructuredStatementFactory::block(statements)
    }

    fn bare(body: &StructuredStatement) -> StructuredStatement {
        let flattened = StructuredBlocks::flatten(body);
        let mut statements: Vec<StructuredStatement> = statements_of(&flattened).to_vec();
        while matches!(statements.last(), Some(StructuredStatement::Break { .. })) {
            statements.pop();
        }

        StructuredStatementFactory::block(statements)
    }

    fn same_bare(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        Self::same_statement_loose(&Self::bare(left), &Self::bare(right))
    }

    fn same_statement_loose(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        match (left, right) {
            (StructuredStatement::Break { .. }, StructuredStatement::Break { .. }) => true,
            (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            (
                StructuredStatement::Block { statements: a, .. },
                StructuredStatement::Block { statements: b, .. },
            ) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| Self::same_statement_loose(x, y))
            }
            (
                StructuredStatement::If {
                    condition: a_condition,
                    then: a_then,
                    otherwise: a_else,
                    ..
                },
                StructuredStatement::If {
                    condition: b_condition,
                    then: b_then,
                    otherwise: b_else,
                    ..
                },
            ) => {
                Self::same_expression_loose(Some(a_condition), Some(b_condition))
                    && Self::same_statement_loose(a_then, b_then)
                    && match (a_else, b_else) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_statement_loose(x, y),
                        _ => false,
                    }
            }
            (
                StructuredStatement::Semantic { statement: a, .. },
                StructuredStatement::Semantic { statement: b, .. },
            ) => Self::same_semantic_loose(a, b),
            _ => StructuredEqualityLocal::same_statement(left, right),
        }
    }

    fn same_semantic_loose(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: a_target,
                    value: a_value,
                },
                SemanticStatementKind::Assign {
                    target: b_target,
                    value: b_value,
                },
            ) => {
                Self::same_expression_loose(Some(a_target), Some(b_target))
                    && Self::same_expression_loose(Some(a_value), Some(b_value))
            }
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => Self::same_expression_loose(Some(a), Some(b)),
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => Self::same_expression_loose(a.as_deref(), b.as_deref()),
            (
                SemanticStatementKind::Throw { value: a, .. },
                SemanticStatementKind::Throw { value: b, .. },
            ) => Self::same_expression_loose(Some(a), Some(b)),
            _ => StructuredEqualityLocal::same_statement(
                &StructuredStatement::Semantic {
                    statement: left.clone(),
                    evidence: left.evidence.clone(),
                },
                &StructuredStatement::Semantic {
                    statement: right.clone(),
                    evidence: right.evidence.clone(),
                },
            ),
        }
    }

    fn same_expression_loose(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        let (Some(left), Some(right)) = (left, right) else {
            return left.is_none() && right.is_none();
        };

        let left = Self::peel(&Arc::new(left.clone()));
        let right = Self::peel(&Arc::new(right.clone()));
        if let (
            SemanticExpressionKind::Call {
                display_name: a_name,
                dispatch: a_dispatch,
                method: a_method,
                receiver: a_receiver,
                arguments: a_args,
                ..
            },
            SemanticExpressionKind::Call {
                display_name: b_name,
                dispatch: b_dispatch,
                method: b_method,
                receiver: b_receiver,
                arguments: b_args,
                ..
            },
        ) = (&left.kind, &right.kind)
        {
            return a_name == b_name
                && a_dispatch == b_dispatch
                && (a_method.is_none() || b_method.is_none() || a_method == b_method)
                && Self::same_expression_loose(a_receiver.as_deref(), b_receiver.as_deref())
                && a_args.len() == b_args.len()
                && a_args
                    .iter()
                    .zip(b_args.iter())
                    .all(|(a, b)| Self::same_expression_loose(Some(a), Some(b)));
        }

        StructuredEqualityLocal::same_expression(Some(&left), Some(&right))
    }

    fn fold_copies(body: &StructuredStatement) -> StructuredStatement {
        let bare = Self::bare(body);
        let mut statements: Vec<StructuredStatement> = statements_of(&bare).to_vec();
        let mut index: i32 = statements.len() as i32 - 1;
        while index >= 0 {
            let current = statements[index as usize].clone();
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target: destination,
                                value: copied,
                            },
                        ..
                    },
                ..
            } = &current
            else {
                index -= 1;
                continue;
            };
            let SemanticExpressionKind::Local {
                id: destination_id, ..
            } = &destination.kind
            else {
                index -= 1;
                continue;
            };
            let Some(source_id) = Self::try_as_local_id(copied) else {
                index -= 1;
                continue;
            };
            if destination_id == &source_id {
                index -= 1;
                continue;
            }

            let mut definition: i32 = -1;
            for look in 0..index {
                if let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: written, ..
                                },
                            ..
                        },
                    ..
                } = &statements[look as usize]
                    && matches!(
                        &written.kind,
                        SemanticExpressionKind::Local { id, .. } if *id == source_id
                    )
                {
                    if definition >= 0 {
                        definition = -1;
                        break;
                    }

                    definition = look;
                }
            }

            if definition < 0 {
                index -= 1;
                continue;
            }
            let assigned = statements[definition as usize].clone();
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    },
                evidence: assigned_evidence,
            } = &assigned
            else {
                index -= 1;
                continue;
            };
            let value = value.clone();
            let assigned_evidence = assigned_evidence.clone();

            let mut blocked = false;
            for look in 0..statements.len() {
                if look as i32 == definition || look as i32 == index {
                    continue;
                }

                if Self::mentions_local(&statements[look], source_id)
                    || (look as i32 > definition
                        && (look as i32) < index
                        && Self::mentions_local(&statements[look], *destination_id))
                {
                    blocked = true;
                    break;
                }
            }

            if blocked {
                index -= 1;
                continue;
            }

            if Self::is_identity(*destination_id, &value) {
                statements.remove(index as usize);
                statements.remove(definition as usize);
                index = statements.len() as i32;
                index -= 1;
                continue;
            }

            // C# `assigned.Statement is Assign copy ? copy with { Target = destination, Value = value } : assigned.Statement`
            let replacement_statement = match &assigned {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: assigned_target,
                                    ..
                                },
                            ..
                        },
                    ..
                } => SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: assigned_target.clone(),
                        value: value.clone(),
                    },
                    evidence: match &assigned {
                        StructuredStatement::Semantic { statement, .. } => {
                            statement.evidence.clone()
                        }
                        _ => unreachable!("checked above"),
                    },
                },
                _ => match &assigned {
                    StructuredStatement::Semantic { statement, .. } => statement.clone(),
                    _ => unreachable!("checked above"),
                },
            };
            // 上面取的是定义处原目标；按 C# 原文换成 destination（拷贝的目标局部）。
            let replacement_statement = match &replacement_statement.kind {
                SemanticStatementKind::Assign { .. } => SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: destination.clone(),
                        value: value.clone(),
                    },
                    evidence: replacement_statement.evidence.clone(),
                },
                _ => replacement_statement,
            };
            statements[definition as usize] = StructuredStatement::Semantic {
                statement: replacement_statement,
                evidence: assigned_evidence,
            };
            statements.remove(index as usize);
            index = statements.len() as i32;
            index -= 1;
        }

        statements.retain(|statement| !Self::is_identity_assign(statement));
        StructuredStatementFactory::block(statements)
    }

    fn try_as_local_id(expression: &Arc<SemanticExpression>) -> Option<i32> {
        match &Self::peel(expression).kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn is_identity(destination_id: i32, value: &Arc<SemanticExpression>) -> bool {
        Self::try_as_local_id(value).is_some_and(|source_id| source_id == destination_id)
    }

    fn is_identity_assign(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        matches!(
            (&target.kind, &value.kind),
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. }
            ) if a == b
        )
    }

    fn terminate(body: &StructuredStatement) -> StructuredStatement {
        let bare = Self::bare(body);
        let statements = statements_of(&bare);
        if statements.is_empty() {
            return StructuredStatementFactory::block(vec![StructuredStatement::Break {
                evidence: body.evidence().clone(),
            }]);
        }

        if Self::ends_with_jump(&statements[statements.len() - 1]) {
            bare
        } else {
            let mut out: Vec<StructuredStatement> = statements.to_vec();
            out.push(StructuredStatement::Break {
                evidence: body.evidence().clone(),
            });
            StructuredStatementFactory::block(out)
        }
    }

    fn ends_with_jump(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Break { .. })
            || matches!(statement, StructuredStatement::Continue { .. })
            || matches!(statement, StructuredStatement::Goto { .. })
            || matches!(
                statement,
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Return { .. }
                            | SemanticStatementKind::Throw { .. },
                        ..
                    },
                    ..
                }
            )
    }

    fn mentions_local(statement: &StructuredStatement, id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                Self::mentions_local_semantic(statement, id)
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::mentions_local(item, id))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::mentions_local_expression(Some(condition), id)
                    || Self::mentions_local(then, id)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::mentions_local(otherwise, id))
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::mentions_local_expression(Some(condition), id)
                    || Self::mentions_local(body, id)
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::mentions_local_expression(Some(condition), id)
                    || Self::mentions_local(body, id)
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                Self::mentions_local_semantic(initializer, id)
                    || Self::mentions_local_expression(Some(condition), id)
                    || Self::mentions_local_semantic(iterator, id)
                    || Self::mentions_local(body, id)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::mentions_local_expression(Some(selector), id)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                            return false;
                        };
                        matches
                            .iter()
                            .any(|matched| Self::mentions_local_expression(Some(matched), id))
                            || Self::mentions_local(body, id)
                    })
                    || Self::mentions_local(default, id)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::mentions_local(body, id) || Self::mentions_local(handler, id)
            }
            _ => false,
        }
    }

    fn mentions_local_semantic(statement: &SemanticStatement, id: i32) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::mentions_local_expression(Some(target), id)
                    || Self::mentions_local_expression(Some(value), id)
            }
            SemanticStatementKind::Expression { value } => {
                Self::mentions_local_expression(Some(value), id)
            }
            SemanticStatementKind::Return { value } => value
                .as_ref()
                .is_some_and(|value| Self::mentions_local_expression(Some(value), id)),
            SemanticStatementKind::Throw { value, .. } => {
                Self::mentions_local_expression(Some(value), id)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_local_expression(Some(argument), id)),
            _ => false,
        }
    }

    fn mentions_local_expression(expression: Option<&SemanticExpression>, id: i32) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        match &expression.kind {
            SemanticExpressionKind::Local { id: local_id, .. } => *local_id == id,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_local_expression(Some(left), id)
                    || Self::mentions_local_expression(Some(right), id)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::mentions_local_expression(Some(operand), id)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::mentions_local_expression(Some(receiver), id))
                    || arguments
                        .iter()
                        .any(|argument| Self::mentions_local_expression(Some(argument), id))
            }
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_some_and(|owner| Self::mentions_local_expression(Some(owner), id)),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::mentions_local_expression(Some(array), id)
                    || Self::mentions_local_expression(Some(index), id)
                    || second
                        .as_ref()
                        .is_some_and(|second| Self::mentions_local_expression(Some(second), id))
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_local_expression(Some(argument), id)),
            SemanticExpressionKind::NewObject { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_local_expression(Some(argument), id)),
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                Self::mentions_local_expression(Some(length), id)
                    || extra_lengths
                        .iter()
                        .any(|item| Self::mentions_local_expression(Some(item), id))
                    || elements
                        .iter()
                        .any(|item| Self::mentions_local_expression(Some(item), id))
            }
            _ => false,
        }
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn switch_cases_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Switch { cases, .. } => cases,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn switch_selector_of(statement: &StructuredStatement) -> &Arc<SemanticExpression> {
    match statement {
        StructuredStatement::Switch { selector, .. } => selector,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn switch_default_of(statement: &StructuredStatement) -> &StructuredStatement {
    match statement {
        StructuredStatement::Switch { default, .. } => default,
        _ => unreachable!("调用点恒为 Switch 变体"),
    }
}

fn case_matches_of(case: &StructuredStatement) -> &[SemanticExpression] {
    match case {
        StructuredStatement::SwitchCase { matches, .. } => matches,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn case_evidence_of(case: &StructuredStatement) -> &EvidenceSet {
    match case {
        StructuredStatement::SwitchCase { evidence, .. } => evidence,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}

fn make_case_with_body(
    original: &StructuredStatement,
    body: StructuredStatement,
) -> StructuredStatement {
    match original {
        StructuredStatement::SwitchCase {
            matches,
            evidence,
            includes_default,
            ..
        } => StructuredStatement::SwitchCase {
            matches: matches.clone(),
            body: Box::new(body),
            evidence: evidence.clone(),
            includes_default: *includes_default,
        },
        other => other.clone(),
    }
}
