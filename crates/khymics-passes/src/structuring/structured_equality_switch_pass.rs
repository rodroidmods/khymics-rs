//! Port of `Khymics.Decompiler/Structuring/StructuredEqualitySwitchPass.cs` (844 lines):
//! 把选择子上的相等级联收成 `switch`。
//!
//! 编译器对稠密 / 稀疏 `switch` 会生成二分查找树：枢轴是
//! `<` / `<=`，叶子才是 `==`。只在每片叶子都能收成
//! 「`selector == K`」或真正的 default 时才转；区间叶子
//! （`c > ':' && c <= ']' && c != '['`）不能收成
//! 单个 `case`——区间里还有别的字符。
//! case 体里还有用户条件时，clang 常写成
//! `if (c != ':' || depth != 0) 默认; else 工作`，等价于
//! `case ':': if (depth == 0) 工作; else 默认`。额外条件不读选择子
//! 才收；读选择子的仍是区间叶子。体相同的 case 合并到同一臂。
//! 空 case 保留。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::goto_cleanup_pass_duplication_budget::StructuredDuplicationBudget;
use super::selector_values::{SelectorTests, SelectorValues};
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_jump_scopes::{FreeJumps, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredEqualitySwitchPass : IStructuredResugaringPass`。
pub struct StructuredEqualitySwitchPass;

impl IStructuredResugaringPass for StructuredEqualitySwitchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let budget = StructuredDuplicationBudget::for_context(context, &body);
        Box::new(Self::rewrite_block(&body, &budget, context))
    }
}

type CaseLeaf = (i64, StructuredStatement, EvidenceSet);

struct Trail {
    equal: Option<i64>,
    domain: SelectorValues,
}

impl Trail {
    fn contains_value(&self, value: i64) -> bool {
        !self
            .domain
            .intersect(&SelectorValues::single(value))
            .is_empty()
    }
}

impl StructuredEqualitySwitchPass {
    fn rewrite_block(
        block: &StructuredStatement,
        budget: &StructuredDuplicationBudget,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match block {
            StructuredStatement::Block { .. } => {
                let mapped: Vec<StructuredStatement> = statements_of(block)
                    .iter()
                    .map(|statement| Self::rewrite_nested(statement, budget, context))
                    .collect();
                StructuredStatementFactory::block(Self::rewrite_flat_chain(mapped, context))
            }
            other => Self::rewrite_nested(other, budget, context),
        }
    }

    /// 平铺的相等早退级联收成 `switch`：
    /// `if (sel == A) return …; if (sel == B) return …; …; 余下` →
    /// `switch (sel) { case A: return …; case B: return …; default: break; } 余下`；
    /// 末尾的 `if (sel != C) return …; 余下` 把 `余下` 收成 `case C:`，`!=` 的体接到 switch 后面。
    fn rewrite_flat_chain(
        statements: Vec<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0;
        while index < statements.len() {
            if let Some((switch, consumed, trailing)) =
                Self::try_flat_chain(&statements[index..], context)
            {
                output.push(switch);
                output.extend(trailing);
                index += consumed;
            } else {
                output.push(statements[index].clone());
                index += 1;
            }
        }
        output
    }

    fn try_flat_chain(
        rest: &[StructuredStatement],
        context: &StructuredResugaringContext,
    ) -> Option<(StructuredStatement, usize, Vec<StructuredStatement>)> {
        let mut selector: Option<Arc<SemanticExpression>> = None;
        let mut cases: Vec<(i64, StructuredStatement, EvidenceSet)> = Vec::new();
        let mut evidence: Option<EvidenceSet> = None;
        let mut index = 0;
        let mut negated_tail: Option<(i64, StructuredStatement)> = None;
        while index < rest.len() {
            let StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence: if_evidence,
            } = &rest[index]
            else {
                break;
            };
            if otherwise
                .as_deref()
                .is_some_and(|block| !statements_of(block).is_empty())
            {
                break;
            }
            let Some((next, value, negated)) = Self::try_equality(condition) else {
                break;
            };
            if let Some(current) = selector.as_ref()
                && !SelectorTests::same_selector(current, &next)
            {
                break;
            }
            if !Self::terminates_with_return(then) {
                break;
            }
            if selector.is_none() {
                selector = Some(next);
                evidence = Some(if_evidence.clone());
            }
            if negated {
                negated_tail = Some((value, (**then).clone()));
                index += 1;
                break;
            }
            cases.push((value, (**then).clone(), if_evidence.clone()));
            index += 1;
        }
        let selector = selector?;
        let evidence = evidence?;
        if cases.len() < 2 {
            return None;
        }
        if !Self::selector_is_enum(&selector, context) {
            return None;
        }
        let mut seen: HashSet<i64> = HashSet::new();
        for (value, _, _) in cases.iter() {
            if !seen.insert(*value) {
                return None;
            }
        }
        let mut trailing: Vec<StructuredStatement> = Vec::new();
        let mut default: StructuredStatement = Self::empty_block();
        if let Some((value, body)) = negated_tail {
            if seen.contains(&value) {
                return None;
            }
            let remaining: Vec<StructuredStatement> = rest[index..].to_vec();
            if remaining.is_empty() {
                default = body;
            } else {
                let case_body = StructuredStatementFactory::block(remaining);
                if Self::terminates_with_return(&case_body) {
                    default = body;
                    cases.push((value, case_body, evidence.clone()));
                } else {
                    cases.push((value, case_body, evidence.clone()));
                    trailing.push(body);
                }
                index = rest.len();
            }
        } else {
            trailing.extend(rest[index..].iter().cloned());
            index = rest.len();
        }
        cases.sort_by_key(|(value, _, _)| *value);
        let arms: Vec<StructuredStatement> = cases
            .into_iter()
            .map(|(value, body, case_evidence)| StructuredStatement::SwitchCase {
                matches: Arc::from(vec![SemanticExpression::constant(
                    ConstValue::I64(value),
                    selector.ty.clone(),
                    case_evidence.clone(),
                )]),
                body: Box::new(Self::terminate(body)),
                evidence: case_evidence,
                includes_default: false,
            })
            .collect();
        let switch = StructuredStatement::Switch {
            selector,
            cases: Arc::from(arms),
            default: Box::new(default),
            evidence,
        };
        Some((switch, index, trailing))
    }

    fn selector_is_enum(
        selector: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
    ) -> bool {
        super::structured_enum_switch_pass::StructuredEnumSwitchPass::enum_key(
            &selector.ty, context,
        )
        .is_some()
    }

    /// 体以 `return` / `throw` 收尾（`break` / `continue` / `goto` 收进 switch 臂会改去处）。
    fn terminates_with_return(body: &StructuredStatement) -> bool {
        let last = match body {
            StructuredStatement::Block { statements, .. } => statements.last(),
            other => Some(other),
        };
        let Some(last) = last else {
            return false;
        };
        matches!(
            last,
            StructuredStatement::Semantic {
                statement: SemanticStatement { kind, .. },
                ..
            } if matches!(
                kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            )
        )
    }

    fn rewrite_if(
        statement: &StructuredStatement,
        budget: &StructuredDuplicationBudget,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = statement
        else {
            return statement.clone();
        };

        // 必须先整棵收集。若先把内层 else-if 收成 switch，外层级联就只剩
        // 一个相等叶子，过不了「至少两个 case」。
        // 带守卫的相等叶子（`sel == a && extra`）守卫不成立时要走剩下的级联：收成 `case a: if (extra) … else 剩下的` 是把剩下的整段抄进这一臂，
        // 几个守卫叶子就抄几份，副本里还会再收出一层层死的 switch（TextCore ValidateHtmlTag：四个 `#` 颜色分支各抄一份几千行的标签哈希 switch，
        // 2000 行的方法成了 26000 行）。净增长记进本方法的抄写额度（每个 case 补的 break 不算），放不下就留着 if 级联。
        if let Some((collected, case_count)) = Self::try_collect(statement)
            && budget.try_spend(
                StructuredDuplicationBudget::count(&collected)
                    - case_count
                    - StructuredDuplicationBudget::count(statement),
            )
        {
            let StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence: switch_evidence,
            } = &collected
            else {
                return statement.clone();
            };
            let rebuilt_cases: Vec<StructuredStatement> = cases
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
                        body: Box::new(Self::rewrite_block(body, budget, context)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    }
                })
                .collect();
            let rewritten = StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(rebuilt_cases),
                default: Box::new(Self::rewrite_block(default, budget, context)),
                evidence: switch_evidence.clone(),
            };
            return Self::split_default(rewritten);
        }

        StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(Self::rewrite_block(then, budget, context)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(Self::rewrite_block(otherwise, budget, context))),
            evidence: evidence.clone(),
        }
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        budget: &StructuredDuplicationBudget,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::If { .. } => Self::rewrite_if(statement, budget, context),
            StructuredStatement::Switch { .. } => {
                Self::split_default(StructuredRewrite::map_blocks(statement, &|inner| {
                    Self::rewrite_block(inner, budget, context)
                }))
            }
            _ => StructuredRewrite::map_blocks(statement, &|inner| {
                Self::rewrite_block(inner, budget, context)
            }),
        }
    }

    /// default 里只剩「选择子 == C」的分派：拆回 `case C:`，其余值仍走 default。LLVM SimplifyCFG 把只给汇合 φ 供常量的
    /// case 并进了 default 的选值（`default: a = x == 8 ? 10 : 1; b = x == 8 ? 20000 : 500;`），也可能留成 default 里的
    /// `if (x == 8) {…} else {…}`；C 不在已有 case 里时两种都等价于多一个 `case 8:`。default（去掉收尾的 break）
    /// 要整个是这样的 if，或者全是以同一个「选择子 == C」为条件、两侧都不调用、不写选择子的选值赋值。
    fn split_default(selection: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } = &selection
        else {
            return selection;
        };

        let flattened = StructuredBlocks::flatten(default);
        let mut statements: Vec<StructuredStatement> = statements_of(&flattened).to_vec();
        if !statements.is_empty()
            && matches!(
                statements[statements.len() - 1],
                StructuredStatement::Break { .. }
            )
        {
            statements.pop();
        }

        let mut taken: HashSet<i64> = HashSet::new();
        if statements.is_empty() {
            return selection;
        }
        for item in cases.iter() {
            let StructuredStatement::SwitchCase {
                matches,
                includes_default,
                ..
            } = item
            else {
                continue;
            };
            if *includes_default {
                return selection;
            }
            for matched in matches.iter() {
                let matched_arc = Arc::new(matched.clone());
                match Self::try_constant(&matched_arc) {
                    Some(label) if taken.insert(label) => {}
                    _ => return selection,
                }
            }
        }

        let mut constant: Option<Arc<SemanticExpression>> = None;
        let mut matched_block: StructuredStatement = Self::empty_block();
        let mut rest: StructuredStatement = Self::empty_block();
        let single_if = if statements.len() == 1 {
            match &statements[0] {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    ..
                } => Some((condition.clone(), (*then).clone(), otherwise.clone())),
                _ => None,
            }
        } else {
            None
        };
        if let Some((condition, then_block, else_block)) = single_if
            && let Some(test) = Self::default_test(&condition, selector)
        {
            constant = Some(test.0.clone());
            let empty_else = || Self::empty_block();
            if test.1 {
                matched_block = else_block
                    .as_ref()
                    .map(|block| (**block).clone())
                    .unwrap_or_else(empty_else);
                rest = *then_block;
            } else {
                matched_block = *then_block;
                rest = else_block
                    .as_ref()
                    .map(|block| (**block).clone())
                    .unwrap_or_else(empty_else);
            }
        } else if !Self::selected_default(
            &statements,
            selector,
            &mut constant,
            &mut matched_block,
            &mut rest,
        ) {
            return selection;
        }

        // 相等一侧什么也不做（default 里只是 if (x != C) …）不拆：拆出来是个空 case。
        let Some(constant_expr) = constant else {
            return selection;
        };
        let Some(value) = Self::try_constant(&constant_expr) else {
            return selection;
        };
        if taken.contains(&value) || statements_of(&matched_block).is_empty() {
            return selection;
        }

        let mut new_cases: Vec<StructuredStatement> = cases.iter().cloned().collect();
        new_cases.push(StructuredStatement::SwitchCase {
            matches: Arc::from(vec![(*constant_expr).clone()]),
            body: Box::new(Self::terminate(matched_block)),
            evidence: evidence.clone(),
            includes_default: false,
        });
        StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(new_cases),
            default: Box::new(rest),
            evidence: evidence.clone(),
        }
    }

    /// 条件是「选择子 == C」或它的否定（同一选择子）：返回常量那一侧与是否取反。
    fn default_test(
        condition: &Arc<SemanticExpression>,
        selector: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let (tested, _, negated) = Self::try_equality(condition)?;
        if !SelectorTests::same_selector(&tested, selector) {
            return None;
        }

        let (unwrapped, _) = Self::unwrap_not(condition);
        let SemanticExpressionKind::Binary { left, right, .. } = &unwrapped.kind else {
            return None;
        };

        Some((
            if Self::try_constant(right).is_some() {
                right.clone()
            } else {
                left.clone()
            },
            negated,
        ))
    }

    /// default 全是 `t = 选择子 == C ? a : b`（同一个 C）：相等一侧收成 `t = a`，其余收成 `t = b`；写回自己的一侧省掉。
    /// 两侧只能是不调用的值（csel 两侧本来都已算好），目标不能是选择子本身。
    fn selected_default(
        statements: &[StructuredStatement],
        selector: &Arc<SemanticExpression>,
        constant: &mut Option<Arc<SemanticExpression>>,
        matched: &mut StructuredStatement,
        rest: &mut StructuredStatement,
    ) -> bool {
        *constant = None;
        *matched = Self::empty_block();
        *rest = Self::empty_block();
        let mut value: Option<i64> = None;
        let mut when_equal: Vec<StructuredStatement> = Vec::new();
        let mut otherwise: Vec<StructuredStatement> = Vec::new();
        for statement in statements {
            let StructuredStatement::Semantic {
                statement: semantic,
                evidence: outer_evidence,
            } = statement
            else {
                return false;
            };
            let SemanticStatementKind::Assign {
                target,
                value: assign_value,
            } = &semantic.kind
            else {
                return false;
            };
            if !matches!(
                target.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
            ) {
                return false;
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &assign_value.kind
            else {
                return false;
            };
            if name.as_ref() != "ssa.select" || arguments.len() != 3 {
                return false;
            }
            let condition = Arc::new(arguments[0].clone());
            let when_true = &arguments[1];
            let when_false = &arguments[2];
            let Some(test) = Self::default_test(&condition, selector) else {
                return false;
            };
            let Some(tested) = Self::try_constant(&test.0) else {
                return false;
            };
            if value.is_some_and(|first| first != tested)
                || SelectorTests::same_selector(target, selector)
                || !Self::call_free(when_true)
                || !Self::call_free(when_false)
            {
                return false;
            }

            value = Some(tested);
            if constant.is_none() {
                *constant = Some(test.0.clone());
            }
            let (equal, other) = if test.1 {
                (when_false, when_true)
            } else {
                (when_true, when_false)
            };
            let rebuild = |picked: &SemanticExpression,
                           target: &Arc<SemanticExpression>,
                           semantic: &SemanticStatement,
                           outer: &EvidenceSet|
             -> StructuredStatement {
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(picked.clone()),
                        },
                        evidence: semantic.evidence.clone(),
                    },
                    evidence: outer.clone(),
                }
            };
            if !SelectorTests::same_selector(&Arc::new(equal.clone()), target) {
                when_equal.push(rebuild(equal, target, semantic, outer_evidence));
            }
            if !SelectorTests::same_selector(&Arc::new(other.clone()), target) {
                otherwise.push(rebuild(other, target, semantic, outer_evidence));
            }
        }

        *matched = StructuredStatementFactory::block(when_equal);
        *rest = StructuredStatementFactory::block(otherwise);
        value.is_some()
    }

    fn call_free(expression: &SemanticExpression) -> bool {
        !khymics_core::ir::SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|item| match &item.kind {
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. } => {
                    true
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.as_ref() != "ssa.select"
                }
                _ => false,
            })
    }

    fn try_collect(root: &StructuredStatement) -> Option<(StructuredStatement, i32)> {
        let mut cases: Vec<CaseLeaf> = Vec::new();
        let mut fallback: Option<StructuredStatement> = None;
        let mut selector: Option<Arc<SemanticExpression>> = None;
        let trail = Trail {
            equal: None,
            domain: SelectorValues::all(),
        };
        if !Self::walk_if(root, &trail, &mut selector, &mut cases, &mut fallback)
            || selector.is_none()
            || cases.len() < 2
        {
            return None;
        }
        let selector = selector?;

        // 叶子里有落到外层循环（或外层 switch）的 break：收进新的 switch 之后它就只跳出这个 switch 了，循环的出口没了
        // （`while (true) { …; if (c == '}') { n--; if (n <= 0) break; } else if (c == '{') n++; }` 收成 switch 之后成了死循环）。
        // C# 没有带标签的 break，这种级联留成 if。
        if cases.iter().any(|item| FreeJumps::of(&item.1).break_)
            || fallback
                .as_ref()
                .is_some_and(|rest| FreeJumps::of(rest).break_)
        {
            return None;
        }

        let mut seen: HashSet<i64> = HashSet::new();
        let mut groups: Vec<(Vec<i64>, StructuredStatement, EvidenceSet)> = Vec::new();
        for (value, body, evidence) in cases {
            if !seen.insert(value) {
                return None;
            }

            if let Some(index) = groups
                .iter()
                .position(|group| Self::same_body(&group.1, &body))
            {
                groups[index].0.push(value);
                continue;
            }

            groups.push((vec![value], body, evidence));
        }

        let mut arms: Vec<StructuredStatement> = Vec::with_capacity(groups.len());
        for (values, body, evidence) in groups.iter() {
            arms.push(StructuredStatement::SwitchCase {
                matches: Arc::from(
                    values
                        .iter()
                        .map(|value| {
                            SemanticExpression::constant(
                                ConstValue::I64(*value),
                                selector.ty.clone(),
                                evidence.clone(),
                            )
                        })
                        .collect::<Vec<_>>(),
                ),
                body: Box::new(Self::terminate(body.clone())),
                evidence: evidence.clone(),
                includes_default: false,
            });
        }
        let case_count = arms.len() as i32;

        Some((
            StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(arms),
                default: Box::new(fallback.unwrap_or_else(Self::empty_block)),
                evidence: root.evidence().clone(),
            },
            case_count,
        ))
    }

    fn walk_if(
        conditional: &StructuredStatement,
        trail: &Trail,
        selector: &mut Option<Arc<SemanticExpression>>,
        cases: &mut Vec<CaseLeaf>,
        fallback: &mut Option<StructuredStatement>,
    ) -> bool {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = conditional
        else {
            return Self::add_leaf(
                StructuredStatementFactory::block(vec![conditional.clone()]),
                trail,
                cases,
                fallback,
                conditional.evidence().clone(),
            );
        };
        let empty = Self::empty_block();
        let else_ref: &StructuredStatement = match otherwise {
            Some(block) => block,
            None => &empty,
        };

        if let Some((next, value, negated)) = Self::try_equality(condition) {
            if let Some(current) = selector.as_ref()
                && !SelectorTests::same_selector(current, &next)
            {
                return Self::add_leaf(
                    StructuredStatementFactory::block(vec![conditional.clone()]),
                    trail,
                    cases,
                    fallback,
                    evidence.clone(),
                );
            }

            if !Self::bind_selector(selector, &next) {
                return false;
            }

            if trail.equal.is_some_and(|already| already != value) {
                return false;
            }

            if !trail.contains_value(value) {
                return false;
            }

            let single = SelectorValues::single(value);
            let matched = Trail {
                equal: Some(value),
                domain: trail.domain.intersect(&single),
            };
            let missed = Trail {
                equal: trail.equal,
                domain: trail.domain.except(&single),
            };
            return if negated {
                Self::walk_block(else_ref, &matched, selector, cases, fallback)
                    && Self::walk_block(then, &missed, selector, cases, fallback)
            } else {
                Self::walk_block(then, &matched, selector, cases, fallback)
                    && Self::walk_block(else_ref, &missed, selector, cases, fallback)
            };
        }

        // `sel == a || sel == b`（短路链收成的复合条件）与它的否定 `sel != a && sel != b`：同一个体的几个 case 标签。
        if let Some((next, values, set_negated)) = Self::try_equality_set(condition) {
            if let Some(grouped) = selector.as_ref()
                && !SelectorTests::same_selector(grouped, &next)
            {
                return Self::add_leaf(
                    StructuredStatementFactory::block(vec![conditional.clone()]),
                    trail,
                    cases,
                    fallback,
                    evidence.clone(),
                );
            }

            if !Self::bind_selector(selector, &next) || trail.equal.is_some() {
                return false;
            }

            let hit: &StructuredStatement = if set_negated { else_ref } else { then };
            let rest_block: &StructuredStatement = if set_negated { then } else { else_ref };
            let mut remaining_domain = trail.domain.clone();
            for label in values.iter().copied() {
                if !trail.contains_value(label) {
                    return false;
                }

                let single = SelectorValues::single(label);
                if !Self::add_leaf(
                    StructuredBlocks::flatten(hit),
                    &Trail {
                        equal: Some(label),
                        domain: trail.domain.intersect(&single),
                    },
                    cases,
                    fallback,
                    evidence.clone(),
                ) {
                    return false;
                }

                remaining_domain = remaining_domain.except(&single);
            }

            return Self::walk_block(
                rest_block,
                &Trail {
                    equal: trail.equal,
                    domain: remaining_domain,
                },
                selector,
                cases,
                fallback,
            );
        }

        if let Some((next, guarded_values, extra, miss_is_then)) =
            Self::try_guarded_equality(condition)
        {
            if let Some(guarded) = selector.as_ref()
                && !SelectorTests::same_selector(guarded, &next)
            {
                return Self::add_leaf(
                    StructuredStatementFactory::block(vec![conditional.clone()]),
                    trail,
                    cases,
                    fallback,
                    evidence.clone(),
                );
            }

            if !Self::bind_selector(selector, &next) {
                return false;
            }

            // 几个值共用一个守卫（`(sel == a || sel == b) && extra`）时，外层已经定下某个值就不是这一形。
            if let Some(already) = trail.equal
                && (guarded_values.len() > 1 || already != guarded_values[0])
            {
                return false;
            }

            let case_body = StructuredStatementFactory::block(vec![StructuredStatement::If {
                condition: extra.clone(),
                then: Box::new((**then).clone()),
                otherwise: otherwise.as_ref().map(|block| Box::new((**block).clone())),
                evidence: evidence.clone(),
            }]);
            let miss: &StructuredStatement = if miss_is_then { then } else { else_ref };
            let mut remaining_domain = trail.domain.clone();
            for label in guarded_values.iter().copied() {
                if !trail.contains_value(label) {
                    return false;
                }

                let single = SelectorValues::single(label);
                if !Self::add_leaf(
                    case_body.clone(),
                    &Trail {
                        equal: Some(label),
                        domain: trail.domain.intersect(&single),
                    },
                    cases,
                    fallback,
                    evidence.clone(),
                ) {
                    return false;
                }

                remaining_domain = remaining_domain.except(&single);
            }

            return Self::walk_block(
                miss,
                &Trail {
                    equal: trail.equal,
                    domain: remaining_domain,
                },
                selector,
                cases,
                fallback,
            );
        }

        if let Some((next, rel_op, rel_constant, rel_flipped, rel_constant_expr)) =
            Self::try_relation(condition)
        {
            if let Some(related) = selector.as_ref()
                && !SelectorTests::same_selector(related, &next)
            {
                return Self::add_leaf(
                    StructuredStatementFactory::block(vec![conditional.clone()]),
                    trail,
                    cases,
                    fallback,
                    evidence.clone(),
                );
            }

            if !Self::bind_selector(selector, &next) {
                return false;
            }

            let mut unsigned: Option<bool> = match &next.ty {
                TypeConstraint::Integer { signedness, .. }
                    if *signedness != Signedness::Unknown =>
                {
                    Some(*signedness == Signedness::Unsigned)
                }
                _ => None,
            };
            let mut saw_relation = false;
            let mut label_template: Option<Arc<SemanticExpression>> = None;
            let Some(holds) = SelectorTests::comparison(
                &rel_op,
                rel_constant,
                rel_flipped,
                &rel_constant_expr,
                &mut unsigned,
                &mut saw_relation,
                &mut label_template,
            ) else {
                return false;
            };

            let then_trail = Trail {
                equal: trail.equal,
                domain: trail.domain.intersect(&holds),
            };
            let else_trail = Trail {
                equal: trail.equal,
                domain: trail.domain.except(&holds),
            };
            return Self::walk_block(then, &then_trail, selector, cases, fallback)
                && Self::walk_block(else_ref, &else_trail, selector, cases, fallback);
        }

        Self::add_leaf(
            StructuredStatementFactory::block(vec![conditional.clone()]),
            trail,
            cases,
            fallback,
            evidence.clone(),
        )
    }

    fn walk_block(
        block: &StructuredStatement,
        trail: &Trail,
        selector: &mut Option<Arc<SemanticExpression>>,
        cases: &mut Vec<CaseLeaf>,
        fallback: &mut Option<StructuredStatement>,
    ) -> bool {
        let flattened = StructuredBlocks::flatten(block);
        let statements = statements_of(&flattened);
        if statements.len() == 1 {
            match &statements[0] {
                StructuredStatement::If { .. } => {
                    let nested = statements[0].clone();
                    return Self::walk_if(&nested, trail, selector, cases, fallback);
                }
                StructuredStatement::Block { .. } => {
                    let inner = statements[0].clone();
                    return Self::walk_block(&inner, trail, selector, cases, fallback);
                }
                _ => {}
            }
        }

        let evidence = flattened.evidence().clone();
        Self::add_leaf(flattened, trail, cases, fallback, evidence)
    }

    fn add_leaf(
        body: StructuredStatement,
        trail: &Trail,
        cases: &mut Vec<CaseLeaf>,
        fallback: &mut Option<StructuredStatement>,
        evidence: EvidenceSet,
    ) -> bool {
        if let Some(value) = trail.equal {
            cases.push((value, body, evidence));
            return true;
        }

        // 枢轴两侧的「剩余」叶子只有在体相同（真正的 default）时才能合并。
        // `c > ':' && c <= ']' && c != '['` 与 `c > ']' && c != '}'` 体不同，整棵树不动。
        if let Some(existing) = fallback.as_ref() {
            return Self::same_body(existing, &body);
        }

        *fallback = Some(body);
        true
    }

    fn bind_selector(
        selector: &mut Option<Arc<SemanticExpression>>,
        next: &Arc<SemanticExpression>,
    ) -> bool {
        let peeled = Self::peel(next);
        if selector.is_none() {
            *selector = Some(peeled);
            return true;
        }

        SelectorTests::same_selector(selector.as_ref().expect("checked above"), &peeled)
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        SelectorTests::peel(expression)
    }

    fn try_equality(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64, bool)> {
        let (unwrapped, mut negated) = Self::unwrap_not(condition);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }

        negated ^= matches!(operator.as_ref(), "!=" | "ne");
        if let Some(value) = Self::try_constant(right)
            && Self::is_switch_selector(left)
        {
            return Some((left.clone(), value, negated));
        }

        if let Some(value) = Self::try_constant(left)
            && Self::is_switch_selector(right)
        {
            return Some((right.clone(), value, negated));
        }

        None
    }

    /// `if (sel != K || extra) 默认; else 工作` 是
    /// `case K: if (extra) 默认; else 工作`。
    /// `if (sel == K && extra) 工作; else 默认` 同形。
    /// 选择子一侧也可以是几个值的相等析取（`(sel == a || sel == b) && extra`，短路链收成的复合条件）
    /// 或它的否定：几个 case 标签共用这个守卫。
    /// 额外条件再读选择子时不收——那是区间，不是单个 case。
    fn try_guarded_equality(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Vec<i64>,
        Arc<SemanticExpression>,
        bool,
    )> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "||" | "&&") {
            return None;
        }

        // 额外条件写在右侧时它只在选择子命中后才求值，正是 case 体里的 if；写在左侧时原来每次都先求它，
        // 收进 case 就成了只在命中时求——只有它只算寄存器值（无调用、无内存读）时两者才没有区别。
        for (side, other, first) in [(left, right, false), (right, left, true)] {
            if let Some((selector, values, negated)) = Self::labels(side)
                && !Self::mentions_selector(other, &selector)
                && Self::is_guarded_shape(operator, negated)
                && (!first || Self::is_register_value(other))
            {
                return Some((selector, values, other.clone(), operator.as_ref() == "||"));
            }
        }

        None
    }

    fn is_register_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") => {
                Self::is_register_value(left) && Self::is_register_value(right)
            }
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
                        | "cast"
                        | "unbox"
                        | "box"
                ) =>
            {
                Self::is_register_value(operand)
            }
            _ => false,
        }
    }

    fn labels(side: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, Vec<i64>, bool)> {
        if let Some((selector, value, negated)) = Self::try_equality(side) {
            return Some((selector, vec![value], negated));
        }

        Self::try_equality_set(side)
    }

    /// 同一选择子上的相等析取 `sel == a || sel == b || …`（`negated` 为假），或它的否定
    /// `sel != a && sel != b && …`（为真）。至少两个值、值不重复。
    fn try_equality_set(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Vec<i64>, bool)> {
        let SemanticExpressionKind::Binary { operator, .. } = &condition.kind else {
            return None;
        };
        if !matches!(operator.as_ref(), "||" | "&&") {
            return None;
        }
        let top_operator = operator.clone();

        let mut leaves: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::flatten_binary(condition, &top_operator, &mut leaves);
        let mut bound: Option<Arc<SemanticExpression>> = None;
        let mut values: Vec<i64> = Vec::new();
        for leaf in leaves.iter() {
            let (leaf_selector, value, leaf_negated) = Self::try_equality(leaf)?;
            if leaf_negated != (top_operator.as_ref() == "&&")
                || bound
                    .as_ref()
                    .is_some_and(|bound| !SelectorTests::same_selector(bound, &leaf_selector))
                || values.contains(&value)
            {
                return None;
            }

            if bound.is_none() {
                bound = Some(leaf_selector);
            }
            values.push(value);
        }

        let selector = bound?;
        let negated = top_operator.as_ref() == "&&";
        if values.len() >= 2 {
            Some((selector, values, negated))
        } else {
            None
        }
    }

    fn flatten_binary(
        expression: &Arc<SemanticExpression>,
        operator: &str,
        output: &mut Vec<Arc<SemanticExpression>>,
    ) {
        if let SemanticExpressionKind::Binary {
            operator: expr_operator,
            left,
            right,
        } = &expression.kind
            && expr_operator.as_ref() == operator
        {
            Self::flatten_binary(left, operator, output);
            Self::flatten_binary(right, operator, output);
            return;
        }

        output.push(expression.clone());
    }

    fn is_guarded_shape(operator: &str, negated: bool) -> bool {
        (operator == "||" && negated) || (operator == "&&" && !negated)
    }

    fn mentions_selector(
        expression: &SemanticExpression,
        selector: &Arc<SemanticExpression>,
    ) -> bool {
        if SelectorTests::same_selector(&Arc::new(expression.clone()), selector) {
            return true;
        }

        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_selector(left, selector) || Self::mentions_selector(right, selector)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::mentions_selector(operand, selector)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver
                    .as_ref()
                    .is_some_and(|receiver| Self::mentions_selector(receiver, selector))
                    || arguments
                        .iter()
                        .any(|argument| Self::mentions_selector(argument, selector))
            }
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_some_and(|owner| Self::mentions_selector(owner, selector)),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::mentions_selector(array, selector)
                    || Self::mentions_selector(index, selector)
                    || second
                        .as_ref()
                        .is_some_and(|second| Self::mentions_selector(second, selector))
            }
            _ => false,
        }
    }

    fn try_relation(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        String,
        i64,
        bool,
        Arc<SemanticExpression>,
    )> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };

        let op: String = match operator.as_ref() {
            "<" | "lt" | "cmp.lt" => "<".to_string(),
            "<=" | "le" | "cmp.le" => "<=".to_string(),
            ">" | "gt" | "cmp.gt" => ">".to_string(),
            ">=" | "ge" | "cmp.ge" => ">=".to_string(),
            "<u" | "<=u" | ">u" | ">=u" => operator.to_string(),
            _ => String::new(),
        };
        if op.is_empty() {
            return None;
        }

        if let Some(constant) = Self::try_constant(right)
            && Self::is_switch_selector(left)
        {
            return Some((left.clone(), op, constant, false, right.clone()));
        }

        if let Some(constant) = Self::try_constant(left)
            && Self::is_switch_selector(right)
        {
            return Some((right.clone(), op, constant, true, left.clone()));
        }

        None
    }

    /// 选择子是整数 / 枚举一类的值。浮点比较链（`fcmp`：`direction != -1f && direction != 1f`）不是 switch：
    /// case 标签按整数发出就成了 `case -1L:`，源码也不会对浮点写 switch。
    fn is_switch_selector(expression: &Arc<SemanticExpression>) -> bool {
        let peeled = Self::peel(expression);
        matches!(
            peeled.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) && !matches!(peeled.ty, TypeConstraint::Float { .. })
    }

    fn unwrap_not(condition: &SemanticExpression) -> (&SemanticExpression, bool) {
        let mut negated = false;
        let mut current = condition;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "!" {
                break;
            }
            negated = !negated;
            current = operand;
        }

        (current, negated)
    }

    /// case 标签：整数常量。整数值的浮点常量（`-1f`）是浮点比较的一侧，不当标签。
    fn try_constant(expression: &Arc<SemanticExpression>) -> Option<i64> {
        let peeled = IntegerWidthMasks::peel_widening(expression);
        if matches!(
            &peeled.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        ) || matches!(peeled.ty, TypeConstraint::Float { .. })
        {
            return None;
        }

        SemanticConstants::try_int64(&peeled)
    }

    fn empty_block() -> StructuredStatement {
        StructuredStatementFactory::block(Vec::<StructuredStatement>::new())
    }

    fn terminate(body: StructuredStatement) -> StructuredStatement {
        let statements = statements_of(&body);
        if statements.is_empty() {
            return StructuredStatementFactory::block(vec![StructuredStatement::Break {
                evidence: body.evidence().clone(),
            }]);
        }

        if Self::ends_with_jump(&statements[statements.len() - 1]) {
            body
        } else {
            let evidence = body.evidence().clone();
            let mut items: Vec<StructuredStatement> = statements.to_vec();
            items.push(StructuredStatement::Break { evidence });
            StructuredStatementFactory::block(items)
        }
    }

    fn ends_with_jump(statement: &StructuredStatement) -> bool {
        matches!(
            statement,
            StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
                | StructuredStatement::Goto { .. }
        ) || matches!(
            statement,
            StructuredStatement::Semantic {
                statement: SemanticStatement { kind, .. },
                ..
            } if matches!(
                kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            )
        )
    }

    fn same_body(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        let left_flat = StructuredBlocks::flatten(left);
        let right_flat = StructuredBlocks::flatten(right);
        Self::same_statement_local(&left_flat, &right_flat)
    }

    // C# `StructuredEquality.SameStatement` 的窄口径镜像：只认 Semantic（窄语义比对）/
    // Goto / GotoCase / Break / Continue / Block / If，其余一律不认。表达式比对走
    // `StructuralEquality::equal_expression`（与同仓其它趟的本地 StructuredEqualityLocal 同口径）。
    fn same_statement_local(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        match (left, right) {
            (
                StructuredStatement::Semantic { statement: a, .. },
                StructuredStatement::Semantic { statement: b, .. },
            ) => Self::same_semantic_local(a, b),
            (
                StructuredStatement::Goto {
                    target_label: a, ..
                },
                StructuredStatement::Goto {
                    target_label: b, ..
                },
            ) => a == b,
            (
                StructuredStatement::GotoCase { case_value: a, .. },
                StructuredStatement::GotoCase { case_value: b, .. },
            ) => same_optional_expression(a.as_deref(), b.as_deref()),
            (StructuredStatement::Break { .. }, StructuredStatement::Break { .. }) => true,
            (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            (
                StructuredStatement::Block { statements: a, .. },
                StructuredStatement::Block { statements: b, .. },
            ) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| Self::same_statement_local(x, y))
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
                StructuralEquality::equal_expression(a_condition, b_condition)
                    && Self::same_statement_local(a_then, b_then)
                    && match (a_else, b_else) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_statement_local(x, y),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn same_semantic_local(left: &SemanticStatement, right: &SemanticStatement) -> bool {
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
                StructuralEquality::equal_expression(a_target, b_target)
                    && StructuralEquality::equal_expression(a_value, b_value)
            }
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => StructuralEquality::equal_expression(a, b),
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    access_width: a_width,
                    ..
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    access_width: b_width,
                    ..
                },
            ) => {
                a_name == b_name
                    && (*a_width == 0 || *b_width == 0 || a_width == b_width)
                    && a_args.len() == b_args.len()
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(x, y)| StructuralEquality::equal_expression(x, y))
            }
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => same_optional_expression(a.as_deref(), b.as_deref()),
            (
                SemanticStatementKind::Throw {
                    value: a_value,
                    runtime_raised: a_raised,
                    is_rethrow: a_rethrow,
                },
                SemanticStatementKind::Throw {
                    value: b_value,
                    runtime_raised: b_raised,
                    is_rethrow: b_rethrow,
                },
            ) => {
                a_rethrow == b_rethrow
                    && a_raised == b_raised
                    && StructuralEquality::equal_expression(a_value, b_value)
            }
            (
                SemanticStatementKind::MemoryFence { .. },
                SemanticStatementKind::MemoryFence { .. },
            ) => true,
            _ => false,
        }
    }
}

fn same_optional_expression(
    left: Option<&SemanticExpression>,
    right: Option<&SemanticExpression>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => StructuralEquality::equal_expression(a, b),
        _ => false,
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
