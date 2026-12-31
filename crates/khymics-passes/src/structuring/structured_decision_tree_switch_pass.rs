//! Port of `Khymics.Decompiler/Structuring/StructuredDecisionTreeSwitchPass.cs` (653 lines):
//! 把同一选择子上的判定树收成一条 `switch`。
//!
//! clang 把稀疏 switch 编成二分查找树：关系枢轴（`x <= 4`）、相等叶子、几张小跳转表，叶子各自 return。
//! IAPPayoutHandler.HandleIAPBuy 写出来是 `if (x > 4) { if (x <= 6) { switch… } if (x == 7) … } else { if (x <= 1) { switch… } … }`，
//! 判定节点还常是提前返回的写法（`if (c) { …; return; } 其余`）。相等级联与「两张 switch 被一个枢轴劈开」各有专门的趟，
//! 这里按值域整棵求：每个判定节点把当前值集合按条件劈开，switch 节点按标签劈开，走到不再测选择子的语句段就是叶子。
//! 叶子都自终结（return / throw / continue / goto，或落出 void 方法的末尾）时，体相同的叶子并成一组标签：有限值集合成 case，
//! 至多一个无限值集合（树之外的值）成 default。判定条件只能是选择子与整数常量的比较（及其 && / || / !），
//! 有符号与无符号比较不混用；叶子里不能有跳出外层的 break（收进 switch 后 break 的去处会变）。至少有一个关系比较、
//! 收出至少两组 case 才收。只看 AST 与 C# 语义，跟脚本、Unity 版本无关。
//!
//! 叶子不自终结时也有一种收法：一条 if 语句（前面可带一句 `t = x - C`）自己就是整棵树，叶子落出去就走到它后面的语句，收成 case 末尾的 break（「就地」）。
//! 枢轴和相等之外还认 LLVM 的位测试 `(uint)(x - C) > K || (1L << (x - C) & M) == 0`：几个相邻的 case 共一个体时 switch 就降成这样（GA_MiniJSON 的转义字符）。
//! 这种写法也可能是源码本来就写的 if，要收出至少三组 case、见过枢轴或位测试才算 switch。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::integer_width_masks::IntegerWidthMasks;

use super::selector_values::{SelectorTests, SelectorValues};
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::FreeJumps;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDecisionTreeSwitchPass : IStructuredResugaringPass`。
pub struct StructuredDecisionTreeSwitchPass;

const MAXIMUM_LABELS: i32 = 256;
const MAXIMUM_LABELS_PER_CASE: i32 = 64;
/// 就地收成 switch 至少要几组 case：两组以内和源码的 if / else if 分不开。
const MINIMUM_IN_PLACE_CASES: usize = 3;
const MINIMUM_CASES: usize = 2;
/// 节点之后的续流会抄进每片落进它的叶子（收成 case 后各写一份）：两条以上的路都流进续流时，只接不超过三句的短尾巴
/// （汇合后的 `alignRTL = num;`），长的不收，免得把共享代码抄成几份。提前返回写法里「否则」就是续流本身，不算抄。
const MAXIMUM_SHARED_TAIL: usize = 3;

impl IStructuredResugaringPass for StructuredDecisionTreeSwitchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let falls_off_as_return = matches!(
            &context.semantic.return_type,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
        );
        // C# 在入参体上数每个局部出现几次；`_mentions` 随实例走。
        let rewriter = DecisionTreeRewriter {
            mentions: StructuredExpressionWalk::count_locals(&body),
        };
        Box::new(rewriter.rewrite_block(&body, falls_off_as_return))
    }
}

/// 每个局部在方法体里出现几次（读写都算）：树里的偏移临时量要全部用在判定上才能随树一起消失。
/// C# `_mentions` 字段的本地镜像（trait 的 `rewrite` 取 `&self`，不就地改公开结构体）。
struct DecisionTreeRewriter {
    mentions: IndexMap<i32, i32>,
}

/// C# 私有 `Tree` 类。
struct Tree {
    selector: Arc<SemanticExpression>,
    falls_off: bool,
    unsigned: Option<bool>,
    saw_relation: bool,
    label_template: Option<Arc<SemanticExpression>>,
    leaves: Vec<(SelectorValues, Vec<StructuredStatement>)>,
    /// 就地：叶子落出去走到 switch 之后的语句，`return;` 不是落出。
    in_place: bool,
    /// 偏移临时量：局部 → 比选择子大多少。
    offsets: HashMap<i32, i64>,
    /// 判定用掉的偏移临时量出现次数。
    consumed: HashMap<i32, i32>,
    /// 已经查过范围的偏移：位测试的移位数要先落在范围里才有意义。
    #[allow(dead_code)]
    range_checked: HashSet<i64>,
}

impl Tree {
    fn new(selector: Arc<SemanticExpression>, falls_off: bool) -> Self {
        Self {
            selector,
            falls_off,
            unsigned: None,
            saw_relation: false,
            label_template: None,
            leaves: Vec::new(),
            in_place: false,
            offsets: HashMap::new(),
            consumed: HashMap::new(),
            range_checked: HashSet::new(),
        }
    }
}

impl DecisionTreeRewriter {
    /// <paramref name="fallsOff"/>：这一块落出去就是 void 方法的末尾（顶层方法体，或它尾部位置上的分支）。
    fn rewrite_block(&self, block: &StructuredStatement, falls_off: bool) -> StructuredStatement {
        let Some(block_statements) = block_statements_opt(block) else {
            return block.clone();
        };
        let tail = StructuredContinuation::previous_visible(
            block_statements,
            block_statements.len() as i32,
        );
        let mut statements: Vec<StructuredStatement> = block_statements
            .iter()
            .enumerate()
            .map(|(index, statement)| {
                self.rewrite_nested(statement, falls_off && index as i32 == tail)
            })
            .collect();
        let mut index: usize = 0;
        while index < statements.len() {
            if let Some(selection) = Self::try_collapse(&statements, index, falls_off) {
                let mut output: Vec<StructuredStatement> = statements[..index].to_vec();
                output.push(selection);
                return StructuredStatementFactory::block(output);
            }

            if let Some((in_place, consumed)) = self.try_collapse_in_place(&statements, index) {
                let mut next: Vec<StructuredStatement> = statements[..index].to_vec();
                next.push(in_place);
                next.extend(statements[(index + consumed)..].iter().cloned());
                statements = next;
            }
            index += 1;
        }

        StructuredStatementFactory::block(statements)
    }

    /// 从 <paramref name="index"/> 起的那条 if（前面可带一句偏移临时量）自己就是整棵树：只看这一两句，叶子落出去就是 switch 之后。
    /// 返回 switch 和它顶掉了几句。
    fn try_collapse_in_place(
        &self,
        statements: &[StructuredStatement],
        index: usize,
    ) -> Option<(StructuredStatement, usize)> {
        let mut at = index;
        let mut selector: Option<Arc<SemanticExpression>> = None;
        if let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target,
                            value: offset_value,
                        },
                    ..
                },
            ..
        } = &statements[at]
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
            && at + 1 < statements.len()
            && let Some(based) = Self::base_of_offset(offset_value)
        {
            selector = Some(based);
            at += 1;
        }

        let StructuredStatement::If {
            condition,
            evidence: root_evidence,
            ..
        } = &statements[at]
        else {
            return None;
        };
        let chosen = match selector {
            Some(selector) => selector,
            None => Self::selector_of(condition)?,
        };

        let mut tree = Tree::new(chosen.clone(), false);
        tree.in_place = true;
        tree.label_template = Some(chosen);
        let head: Vec<StructuredStatement> = statements[index..(at + 1)].to_vec();
        if !Self::interpret(&mut tree, &head, 0, SelectorValues::all(), 0)
            || !tree.saw_relation
            || tree
                .consumed
                .iter()
                .any(|(key, value)| self.mentions.get(key).copied().unwrap_or(0) != *value)
        {
            return None;
        }

        Self::assemble(&tree, root_evidence, MINIMUM_IN_PLACE_CASES)
            .map(|selection| (selection, at + 1 - index))
    }

    /// `x - C` / `x + C`（外面可带宽度转换）里的 x。
    fn base_of_offset(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let current = Self::peel_offset(value);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-" | "+") {
            return None;
        }
        if SelectorTests::try_constant(right).is_some() && Self::is_selector(left) {
            Some(left.clone())
        } else {
            None
        }
    }

    fn peel_offset(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = IntegerWidthMasks::peel_widening(expression);
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "int_convert"
                    | "uint_convert"
                    | "truncate"
                    | "zero_extend"
                    | "sign_extend"
            ) {
                break;
            }
            current = IntegerWidthMasks::peel_widening(operand);
        }
        current
    }

    /// <paramref name="value"/> 比选择子大多少（经偏移临时量看）；不是选择子上的偏移时为空。
    fn offset_from_selector(tree: &Tree, value: &Arc<SemanticExpression>) -> Option<i64> {
        let current = Self::peel_offset(value);

        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(known) = tree.offsets.get(id)
        {
            return Some(*known);
        }

        if Self::same_selector(&current, &tree.selector) {
            return Some(0);
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-" | "+") {
            return None;
        }
        let amount = SelectorTests::try_constant(right)?;
        let inner = Self::offset_from_selector(tree, left)?;
        Some(if operator.as_ref() == "+" {
            inner.wrapping_add(amount)
        } else {
            inner.wrapping_sub(amount)
        })
    }

    fn rewrite_nested(&self, statement: &StructuredStatement, tail: bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement, tail),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.rewrite_block(then, tail)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.rewrite_block(otherwise, tail))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body, false)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body, false)),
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
                body: Box::new(self.rewrite_block(body, false)),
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
                body: Box::new(self.rewrite_block(body, false)),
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
                body: Box::new(self.rewrite_block(body, false)),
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
                                body: Box::new(self.rewrite_block(body, tail)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_block(default, tail)),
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
                body: Box::new(self.rewrite_block(body, false)),
                handler: Box::new(self.rewrite_block(handler, false)),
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

    fn try_collapse(
        statements: &[StructuredStatement],
        index: usize,
        falls_off: bool,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            evidence,
            ..
        } = &statements[index]
        else {
            return None;
        };
        let selector = Self::selector_of(condition)?;

        let mut tree = Tree::new(selector, falls_off);
        if !Self::interpret(&mut tree, statements, index, SelectorValues::all(), 0)
            || !tree.saw_relation
            || tree.label_template.is_none()
        {
            return None;
        }

        Self::assemble(&tree, evidence, MINIMUM_CASES)
    }

    /// 叶子按体分组，有限值集合成 case，至多一个无限值集合成 default。
    fn assemble(
        tree: &Tree,
        evidence: &EvidenceSet,
        minimum_cases: usize,
    ) -> Option<StructuredStatement> {
        let mut groups: Vec<(SelectorValues, Vec<StructuredStatement>)> = Vec::new();
        for (values, body) in tree.leaves.iter() {
            if let Some(group) = groups
                .iter_mut()
                .find(|group| Self::same_body(&group.1, body))
            {
                group.0 = group.0.union(values);
            } else {
                groups.push((values.clone(), body.clone()));
            }
        }

        let mut cases: Vec<(i64, StructuredStatement)> = Vec::new();
        let mut fallback: Option<StructuredStatement> = None;
        let mut labels: i32 = 0;
        for (values, body) in groups.iter() {
            let Some(finite) = values.enumerate(MAXIMUM_LABELS_PER_CASE) else {
                if fallback.is_some() {
                    return None;
                }

                fallback = Some(Self::terminate(body, evidence));
                continue;
            };

            labels += finite.len() as i32;
            if labels > MAXIMUM_LABELS {
                return None;
            }

            let template = tree.label_template.as_ref().expect("LabelTemplate 已定");
            cases.push((
                finite[0],
                StructuredStatement::SwitchCase {
                    matches: Arc::from(
                        finite
                            .iter()
                            .map(|value| SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(*value),
                                    written_to_register: false,
                                },
                                ty: template.ty.clone(),
                                evidence: evidence.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    body: Box::new(Self::terminate(body, evidence)),
                    evidence: evidence.clone(),
                    includes_default: false,
                },
            ));
        }

        if cases.len() < minimum_cases {
            return None;
        }
        cases.sort_by_key(|(first, _)| *first);
        let default = match fallback {
            Some(otherwise)
                if !(if tree.in_place {
                    Self::is_only_break(&otherwise)
                } else {
                    Self::is_bare_fall_off(&otherwise)
                }) =>
            {
                otherwise
            }
            _ => StructuredStatementFactory::block(Vec::<StructuredStatement>::new()),
        };
        Some(StructuredStatement::Switch {
            selector: tree.selector.clone(),
            cases: Arc::from(cases.into_iter().map(|(_, case)| case).collect::<Vec<_>>()),
            default: Box::new(default),
            evidence: evidence.clone(),
        })
    }

    /// 从 `start` 起的语句段在值集合 `domain` 上的判定树：判定节点往下劈，其余就是叶子。
    /// 不是完整判定树（条件不是选择子比较、叶子不自终结、叶子里有会改去处的 break）时返回 false。
    fn interpret(
        tree: &mut Tree,
        statements: &[StructuredStatement],
        start_in: usize,
        domain: SelectorValues,
        depth: i32,
    ) -> bool {
        if domain.is_empty() {
            return true;
        }

        if depth > 32 {
            return false;
        }

        let mut start = start_in;
        while start < statements.len() && StructuredContinuation::is_invisible(&statements[start]) {
            start += 1;
        }

        let rest_from = start + usize::from(start < statements.len());
        let rest = &statements[rest_from.min(statements.len())..];

        // If 节点（Predicate 成立才算判定节点）。
        if let Some(StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        }) = statements.get(start)
            && let Some(holds) = Self::predicate(tree, condition, &domain)
        {
            for read in SemanticExpressionWalk::all(Some(condition)).iter() {
                if let SemanticExpressionKind::Local { id, .. } = &read.kind
                    && tree.offsets.contains_key(id)
                {
                    *tree.consumed.entry(*id).or_insert(0) += 1;
                }
            }

            let then_flows = !Self::transfers(statements_of(then));
            let else_flows = otherwise.is_none()
                || !Self::transfers(
                    otherwise
                        .as_ref()
                        .map(|block| statements_of(block))
                        .unwrap_or(&[]),
                );
            if then_flows
                && else_flows
                && (Self::size(rest) > MAXIMUM_SHARED_TAIL
                    || rest.iter().any(StructuredLabels::contains_label))
            {
                return false;
            }

            let then_statements: Vec<StructuredStatement> = if then_flows {
                Self::concat(statements_of(then), rest)
            } else {
                statements_of(then).to_vec()
            };
            let then_ok = Self::interpret(
                tree,
                &then_statements,
                0,
                domain.intersect(&holds),
                depth + 1,
            );
            let else_statements: Vec<StructuredStatement> = match otherwise {
                Some(else_block) if else_flows => Self::concat(statements_of(else_block), rest),
                Some(else_block) => statements_of(else_block).to_vec(),
                None => rest.to_vec(),
            };
            let else_ok = then_ok
                && Self::interpret(tree, &else_statements, 0, domain.except(&holds), depth + 1);
            return else_ok;
        }

        // Switch 节点（选择子相同、没有与 default 同节的标签才算）。
        if let Some(StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        }) = statements.get(start)
            && Self::same_selector(selector, &tree.selector)
            && cases.iter().all(|item| {
                !matches!(
                    item,
                    StructuredStatement::SwitchCase {
                        includes_default: true,
                        ..
                    }
                )
            })
        {
            let flowing = cases
                .iter()
                .map(|item| case_body_of(item))
                .chain(std::iter::once(default.as_ref()))
                .filter(|body| {
                    !Self::transfers(statements_of(body))
                        || Self::ends_with_break(statements_of(body))
                })
                .count();
            if flowing > 1 && Self::size(rest) > MAXIMUM_SHARED_TAIL {
                return false;
            }

            let mut covered = SelectorValues::none();
            for item in cases.iter() {
                let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                    return false;
                };
                let mut values = SelectorValues::none();
                for matched in matches.iter() {
                    let Some(label) = SelectorTests::try_constant(&Arc::new(matched.clone()))
                    else {
                        return false;
                    };
                    if tree.label_template.is_none() {
                        tree.label_template = Some(Arc::new(matched.clone()));
                    }
                    values = values.union(&SelectorValues::single(label));
                }

                let Some(flow) = Self::case_flow(body, rest) else {
                    return false;
                };
                if !Self::interpret(
                    tree,
                    &flow,
                    0,
                    domain.intersect(&values).except(&covered),
                    depth + 1,
                ) {
                    return false;
                }

                covered = covered.union(&values);
            }

            return Self::case_flow(default, rest).is_some_and(|otherwise| {
                Self::interpret(tree, &otherwise, 0, domain.except(&covered), depth + 1)
            });
        }

        // `t = x - C`，下一句的判定读它：不是叶子，判定收走之后它也没了。
        if let Some(StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target,
                            value: offset_value,
                        },
                    ..
                },
            ..
        }) = statements.get(start)
            && tree.in_place
            && matches!(target.kind, SemanticExpressionKind::Local { id: _, .. })
        {
            let temporary_id = match &target.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!("checked above"),
            };
            if let Some(offset) = Self::offset_from_selector(tree, offset_value)
                && offset != 0
                && rest
                    .iter()
                    .find(|item| !StructuredContinuation::is_invisible(item))
                    .is_some_and(|item| matches!(item, StructuredStatement::If { .. }))
            {
                tree.offsets.insert(temporary_id, offset);
                *tree.consumed.entry(temporary_id).or_insert(0) += 1;
                return Self::interpret(tree, rest, 0, domain, depth + 1);
            }
        }

        let leaf = Self::leaf(
            &statements[start.min(statements.len())..],
            tree.falls_off,
            tree.in_place,
        );
        let Some(leaf) = leaf else {
            return false;
        };
        if Self::breaks_out(&leaf) {
            return false;
        }

        tree.leaves.push((domain, leaf));
        true
    }

    /// 条件是选择子与整数常量的比较（及其 && / || / !）时，返回条件成立的值集合；第一次见到时定下选择子的有无符号。
    fn predicate(
        tree: &mut Tree,
        condition: &Arc<SemanticExpression>,
        domain: &SelectorValues,
    ) -> Option<SelectorValues> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::predicate(tree, operand, domain)
                    .map(|inner| SelectorValues::all().except(&inner))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" => {
                let left_holds = Self::predicate(tree, left, domain)?;
                let right_holds = Self::predicate(tree, right, &domain.intersect(&left_holds))?;
                Some(left_holds.intersect(&right_holds))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" => {
                let left_holds = Self::predicate(tree, left, domain)?;
                let right_holds = Self::predicate(tree, right, &domain.except(&left_holds))?;
                Some(left_holds.union(&right_holds))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let (operand, constant, flipped) =
                    if let Some(right_value) = SelectorTests::try_constant(right) {
                        (Some(left.clone()), right_value, false)
                    } else if let Some(left_value) = SelectorTests::try_constant(left) {
                        (Some(right.clone()), left_value, true)
                    } else {
                        (None, 0, false)
                    };
                if let Some(operand) = &operand
                    && tree.in_place
                    && let Some(offset_holds) =
                        Self::offset_predicate(tree, operator, operand, constant, flipped, domain)
                {
                    return Some(offset_holds);
                }

                let operand = operand?;
                if !Self::same_selector(&operand, &tree.selector) {
                    return None;
                }

                let label = if flipped { left } else { right };
                SelectorTests::comparison(
                    operator,
                    constant,
                    flipped,
                    label,
                    &mut tree.unsigned,
                    &mut tree.saw_relation,
                    &mut tree.label_template,
                )
            }
            _ => None,
        }
    }

    /// LLVM 把几个相邻的 case 降成的两步：范围 `(uint)(x - C) > K` 和位测试 `(1L << (x - C) & M) != 0`。
    /// 位测试只有在当前到达值域 `domain` 已严格证明落在不发生模回绕的移位区间 `[0, bitWidth - 1]` 内时才认。
    fn offset_predicate(
        tree: &mut Tree,
        op: &str,
        operand: &Arc<SemanticExpression>,
        constant: i64,
        flipped: bool,
        domain: &SelectorValues,
    ) -> Option<SelectorValues> {
        let relation = op.strip_suffix('u').unwrap_or(op);
        if matches!(relation, "<" | "<=" | ">" | ">=")
            && (op.ends_with('u')
                || matches!(
                    &operand.ty,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                ))
            && constant >= 0
            && let Some(offset) = Self::offset_from_selector(tree, operand)
            && offset != 0
        {
            // 仅当操作数没有截断宽选择子（如 (uint)(longExpr - C) 丢失高 32 位）且上界不溢出才可折叠范围测试。
            if matches!(&operand.ty, TypeConstraint::Integer { width: 32, .. })
                && matches!(&tree.selector.ty, TypeConstraint::Integer { width: 64, .. })
            {
                return None;
            }

            let effective = if flipped {
                SelectorTests::flip(relation)
            } else {
                relation
            };
            let upper = if matches!(effective, "<" | ">=") {
                constant - 1
            } else {
                constant
            };
            if upper < 0 {
                return None;
            }

            let low = offset.checked_neg()?;
            let high = upper.checked_sub(offset)?;

            let inside = SelectorValues::all()
                .intersect(&SelectorValues::relation(">=", low))
                .intersect(&SelectorValues::relation("<=", high));
            tree.saw_relation = true;
            return Some(if matches!(effective, "<" | "<=") {
                inside
            } else {
                SelectorValues::all().except(&inside)
            });
        }

        if matches!(relation, "==" | "!=")
            && constant == 0
            && let SemanticExpressionKind::Binary {
                operator: and_operator,
                left: tested_left,
                right: tested_right,
            } = &operand.kind
            && and_operator.as_ref() == "&"
        {
            let (masked, mask) = if let Some(mask) = SelectorTests::try_constant(tested_right) {
                (tested_left.clone(), mask)
            } else if let Some(mask) = SelectorTests::try_constant(tested_left) {
                (tested_right.clone(), mask)
            } else {
                return None;
            };
            let SemanticExpressionKind::Binary {
                operator: shift_operator,
                left: bit_left,
                right: bit_right,
            } = &masked.kind
            else {
                return None;
            };
            if shift_operator.as_ref() != "<<" {
                return None;
            }
            let one = SelectorTests::try_constant(bit_left);
            if one != Some(1) {
                return None;
            }
            let Some(shifted) = Self::offset_from_selector(tree, bit_right) else {
                return None;
            };
            if shifted == 0 {
                return None;
            }

            let bit_width: i64 = if matches!(&masked.ty, TypeConstraint::Integer { width: 32, .. })
            {
                32
            } else {
                64
            };
            let valid_low = shifted.checked_neg()?;
            let valid_high = (bit_width - 1).checked_sub(shifted)?;

            let valid_range = SelectorValues::all()
                .intersect(&SelectorValues::relation(">=", valid_low))
                .intersect(&SelectorValues::relation("<=", valid_high));
            if !domain.except(&valid_range).is_empty() {
                return None;
            }

            let mut set = SelectorValues::none();
            for index in 0..bit_width {
                if ((mask as u64) >> index) & 1 != 0 {
                    set = set.union(&SelectorValues::single(index - shifted));
                }
            }

            tree.saw_relation = true;
            return Some(if relation == "!=" {
                set
            } else {
                SelectorValues::all().except(&set)
            });
        }

        None
    }

    /// 条件里第一个和整数常量比较的那一侧：判定树的选择子（局部、形参或字段，宽度转换剥掉）。
    fn selector_of(condition: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::selector_of(operand)
            }
            SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), "&&" | "||") =>
            {
                Self::selector_of(left)
            }
            SemanticExpressionKind::Binary { left, right, .. }
                if SelectorTests::try_constant(right).is_some() && Self::is_selector(left) =>
            {
                Some(left.clone())
            }
            SemanticExpressionKind::Binary { left, right, .. }
                if SelectorTests::try_constant(left).is_some() && Self::is_selector(right) =>
            {
                Some(right.clone())
            }
            _ => None,
        }
    }

    fn is_selector(expression: &Arc<SemanticExpression>) -> bool {
        SelectorTests::is_selector(expression)
    }

    fn same_selector(left: &SemanticExpression, right: &Arc<SemanticExpression>) -> bool {
        SelectorTests::same_selector(&Arc::new(left.clone()), right)
    }

    /// case 体接着走的语句段：体末的 break（跳出这张 switch）去掉、接上 switch 之后的语句；体里别处还有跳出这张 switch 的 break 时放弃。
    fn case_flow(
        body: &StructuredStatement,
        rest: &[StructuredStatement],
    ) -> Option<Vec<StructuredStatement>> {
        let statements = statements_of(body);
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        let exits =
            last >= 0 && matches!(statements[last as usize], StructuredStatement::Break { .. });
        let head: &[StructuredStatement] = if exits {
            &statements[..last as usize]
        } else {
            statements
        };
        if Self::breaks_out(head) {
            return None;
        }

        if exits
            || last < 0
            || !StructuredContinuation::always_transfers(&statements[last as usize])
        {
            Some(Self::concat(head, rest))
        } else {
            Some(head.to_vec())
        }
    }

    fn concat(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
    ) -> Vec<StructuredStatement> {
        if left.is_empty() {
            right.to_vec()
        } else if right.is_empty() {
            left.to_vec()
        } else {
            let mut output = left.to_vec();
            output.extend(right.iter().cloned());
            output
        }
    }

    fn transfers(statements: &[StructuredStatement]) -> bool {
        StructuredContinuation::ends_with_transfer(&StructuredStatementFactory::block(
            statements.to_vec(),
        )) && !Self::ends_with_break(statements)
    }

    fn ends_with_break(statements: &[StructuredStatement]) -> bool {
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        last >= 0 && matches!(statements[last as usize], StructuredStatement::Break { .. })
    }

    fn size(statements: &[StructuredStatement]) -> usize {
        statements
            .iter()
            .map(|statement| match statement {
                StructuredStatement::Block { statements, .. } => Self::size(statements),
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    1 + Self::size(statements_of(then))
                        + otherwise
                            .as_ref()
                            .map(|block| Self::size(statements_of(block)))
                            .unwrap_or(0)
                }
                _ if StructuredContinuation::is_invisible(statement) => 0,
                _ => 1,
            })
            .sum()
    }

    /// 叶子：截到第一句一定转移走的语句为止（之后的到不了）。没有这样的语句时整段落出——只在 void 方法的顶层末尾成立；
    /// 那里末尾的 `return;` 与落出是一回事，去掉它，体相同的叶子才认得出是同一组。不自终结时返回 null。
    fn leaf(
        statements: &[StructuredStatement],
        falls_off: bool,
        in_place: bool,
    ) -> Option<Vec<StructuredStatement>> {
        for index in 0..statements.len() {
            if !StructuredContinuation::always_transfers(&statements[index]) {
                continue;
            }

            if matches!(statements[index], StructuredStatement::Break { .. }) {
                return None;
            }

            // 终结语句之后若仍有标签（外层 goto 的落点），绝不能截断丢弃！
            for tail in (index + 1)..statements.len() {
                if StructuredLabels::contains_label(&statements[tail]) {
                    return None;
                }
            }

            let is_bare_return = matches!(
                &statements[index],
                StructuredStatement::Semantic {
                    statement: khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        ..
                    },
                    ..
                }
            );
            return Some(if falls_off && is_bare_return {
                statements[..index].to_vec()
            } else {
                statements[..(index + 1)].to_vec()
            });
        }

        if falls_off || in_place {
            Some(statements.to_vec())
        } else {
            None
        }
    }

    /// 不在内层循环 / switch 里的 break：它跳出的是包着这棵树的循环，收进 switch 以后就成了跳出 switch。
    fn breaks_out(statements: &[StructuredStatement]) -> bool {
        FreeJumps::of_statements(statements.iter()).break_
    }

    /// case 体收尾：自己转移走的照旧；落出方法末尾的补 break（switch 之后就是方法末尾）。
    fn terminate(body: &[StructuredStatement], evidence: &EvidenceSet) -> StructuredStatement {
        let last = StructuredContinuation::previous_visible(body, body.len() as i32);
        if last >= 0 && StructuredContinuation::always_transfers(&body[last as usize]) {
            StructuredStatementFactory::block(body.to_vec())
        } else {
            let mut statements = body.to_vec();
            statements.push(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
            StructuredStatementFactory::block(statements)
        }
    }

    fn is_only_break(block: &StructuredStatement) -> bool {
        statements_of(block).iter().all(|statement| {
            matches!(statement, StructuredStatement::Break { .. })
                || StructuredContinuation::is_invisible(statement)
        })
    }

    fn is_bare_fall_off(block: &StructuredStatement) -> bool {
        let statements = statements_of(block);
        if statements.iter().all(|statement| {
            matches!(statement, StructuredStatement::Break { .. })
                || StructuredContinuation::is_invisible(statement)
        }) {
            return true;
        }
        let visible: Vec<&StructuredStatement> = statements
            .iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .collect();
        visible.len() == 1
            && matches!(
                visible[0],
                StructuredStatement::Semantic {
                    statement: khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        ..
                    },
                    ..
                }
            )
    }

    fn same_body(left: &[StructuredStatement], right: &[StructuredStatement]) -> bool {
        StructuredEqualityLocal::same_statement(
            &StructuredStatementFactory::block(left.to_vec()),
            &StructuredStatementFactory::block(right.to_vec()),
        )
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn block_statements_opt(statement: &StructuredStatement) -> Option<&[StructuredStatement]> {
    match statement {
        StructuredStatement::Block { statements, .. } => Some(statements),
        _ => None,
    }
}

fn case_body_of(case: &StructuredStatement) -> &StructuredStatement {
    match case {
        StructuredStatement::SwitchCase { body, .. } => body,
        _ => unreachable!("Switch.cases 恒为 SwitchCase 变体"),
    }
}
