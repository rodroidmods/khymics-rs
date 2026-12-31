//! Port of `Khymics.Decompiler/Structuring/StructuredStringSwitchPass.cs` (962 lines):
//! Roslyn 的字符串 switch 收回 `switch (s) { case "x": … }`。
//!
//! case 多时 Roslyn 先算 `<PrivateImplementationDetails>.ComputeStringHash(s)`（FNV-1a），按哈希二分 / 跳转，
//! 每片叶子再用 `s == "x"` 确认；clang 再把它编成比较树。结构化出来是几十行嵌套的
//! `if (h > K) … if (h != K || !(s == "x")) 默认; 体`。
//!
//! 判定靠模拟执行，不靠形状：对树里出现过的每个字面量 L，取 h = FNV-1a(L)、s = L 走一遍决策节点（只读 h 与 s 的 if / switch），
//! 走到的语句就是 L 的 case 体，而且途中必须真的确认过 `s == L`；再对比较常数切出的每段哈希各取代表值、
//! 令 s 不等于任何字面量走一遍，走到的必须都是同一个默认体（s 为 null 时哈希是 0，也在代表值里）。
//! 体落出树的补 `break;`；体相同的字面量合成一个 case 的多个标签。h 只能在树里被读，s 在树里不能被写。
//! 只用 Roslyn 的代码生成约定（那个哈希函数和 op_Equality 确认），不绑游戏、类型名或 Unity 版本。

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{FreeJumps, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredStringSwitchPass : IStructuredResugaringPass`。
pub struct StructuredStringSwitchPass;

/// 决策节点里的原子：读哈希局部（或哈希调用本身）的无符号比较，和 s 与字符串常量的相等。
/// `hash_local` 为空时哈希就是选择子里的那次调用。
struct Decider {
    hash_local: Option<i32>,
    subject: Arc<SemanticExpression>,
    literals: HashSet<i32>,
}

impl Decider {
    fn is_hash(&self, expression: &SemanticExpression) -> bool {
        match self.hash_local {
            Some(id) => {
                matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
            }
            None => Self::hashed_subject(expression)
                .is_some_and(|subject| Self::same_subject(&subject, &self.subject)),
        }
    }

    fn same_subject(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// `<PrivateImplementationDetails>.ComputeStringHash(s)` 的 s（局部或形参），否则为空。
    fn hashed_subject(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if display_name.as_ref() != "ComputeStringHash"
            || receiver.is_some()
            || arguments.len() != 1
            || !matches!(
                arguments[0].kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            || !method
                .declaring_type
                .name
                .contains("PrivateImplementationDetails")
        {
            return None;
        }

        Some(Arc::new(arguments[0].clone()))
    }
}

/// 一次模拟的输入：哈希值，和 s 等于哪个字面量（为空表示一个也不等）。
#[derive(Clone)]
struct Input {
    hash: u32,
    literal: Option<String>,
}

/// 一次模拟走到的叶子：执行到的非决策语句、是否落出树、途中是否确认过 `s == 字面量`。
#[derive(Default)]
struct Run {
    body: Vec<StructuredStatement>,
    exited: bool,
    confirmed: bool,
    failed: bool,
    /// 刚执行了一句离开哈希 switch 的 break（之后接着执行那个 switch 后面的语句）。
    left_switch: bool,
    /// 分发字面量局部此刻的值。
    literals: HashMap<i32, String>,
}

struct HashCompareResult {
    operator: String,
    constant: u32,
    signed: bool,
}

struct StringCompareResult {
    literal: Option<String>,
    constant: Option<Arc<SemanticExpression>>,
    local: Option<i32>,
    equal: bool,
}

impl IStructuredResugaringPass for StructuredStringSwitchPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        Box::new(Self::rewrite_block(&body, &counts))
    }
}

impl StructuredStringSwitchPass {
    fn rewrite_block(
        block: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
    ) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::rewrite_nested(block, counts);
        }

        let mut items: Vec<StructuredStatement> = statements_of(block)
            .iter()
            .map(|statement| Self::rewrite_nested(statement, counts))
            .collect();
        let mut changed = items
            .iter()
            .zip(statements_of(block).iter())
            .any(|(item, original)| item != original);
        let mut index: usize = 0;
        while index < items.len() {
            // 选择子直接是哈希调用（跳转表，或比较树收成的 switch）：switch (ComputeStringHash(s)) { … }
            // 后面的语句是落出 switch 的那条路接着走的（没有一个哈希对上时的默认）；它们留在原处，不并进哪一段。
            let direct_subject = match &items[index] {
                StructuredStatement::Switch { selector, .. } => Decider::hashed_subject(selector),
                _ => None,
            };
            if let Some(direct_subject) = direct_subject {
                let decider = Decider {
                    hash_local: None,
                    subject: direct_subject,
                    literals: HashSet::new(),
                };
                let mut built = items[index].clone();
                let mut absorbed = false;
                if Self::try_build(
                    &[items[index].clone()],
                    &items[(index + 1)..],
                    false,
                    &decider,
                    counts,
                    &mut built,
                    &mut absorbed,
                ) {
                    items[index] = built;
                    changed = true;
                }
                index += 1;
                continue;
            }

            let hash_assign = match &items[index] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                    match &target.kind {
                        // value 是 &Arc<SemanticExpression>，此处取 Arc 克隆（值克隆要用 (**value).clone()）。
                        SemanticExpressionKind::Local { id, .. } => Some((*id, value.clone())),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((hash_id, hash_value)) = hash_assign else {
                index += 1;
                continue;
            };
            let Some(subject) = Decider::hashed_subject(&hash_value) else {
                index += 1;
                continue;
            };

            // 中间只许有声明占位（`text = Uninitialized()` / `text = Default()`）。
            let mut tree = index + 1;
            while tree < items.len() && Self::is_placeholder(&items[tree]) {
                tree += 1;
            }

            if tree >= items.len() {
                index += 1;
                continue;
            }

            // 共用一个体的几个 case 被 clang 跨跳合并时，字面量先按哈希选进一个局部，之后统一 `s == x8` 确认：
            // 只被赋字符串常量（或占位）、只在确认里读、别处不出现的局部当作分发用的字面量。
            let rest: Vec<StructuredStatement> = items[(index + 1)..].to_vec();
            let literal_ids = Self::dispatch_literals(&rest, &subject, counts);
            let decider = Decider {
                hash_local: Some(hash_id),
                subject: subject.clone(),
                literals: literal_ids.clone(),
            };
            // 分发一直延伸到最后一个含决策节点的语句；之后是公共尾巴。
            let mut end = tree;
            for at in tree..items.len() {
                if Self::has_decision(&items[at], &decider) {
                    end = at;
                }
            }

            let region: Vec<StructuredStatement> = items[tree..=end].to_vec();
            let tail: Vec<StructuredStatement> = items[(end + 1)..].to_vec();
            // 哈希与分发树之间的声明占位（`x20 = Default()`）只是声明：那里的出现不算分发树外的读写。
            let mut outside: IndexMap<i32, i32> = counts.clone();
            for placeholder in items[(index + 1)..tree].iter() {
                for node in StructuredExpressionWalk::all(placeholder) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && let Some(seen) = outside.get_mut(id)
                    {
                        *seen -= 1;
                    }
                }
            }

            let mut rewritten = items[index].clone();
            let mut absorbed_tail = false;
            if counts.get(&hash_id).copied().unwrap_or(0)
                != 1 + region
                    .iter()
                    .map(|statement| Self::occurrences(statement, hash_id))
                    .sum::<i32>()
                || !Self::try_build(
                    &region,
                    &tail,
                    true,
                    &decider,
                    &outside,
                    &mut rewritten,
                    &mut absorbed_tail,
                )
            {
                index += 1;
                continue;
            }

            // 哈希与分发字面量局部的定义随后都删掉：建好的 switch 与留在后面的尾巴里不能再读它们
            // （没展开的选择——臂里有调用——条件里的 `s == x8` 就是这种读）。
            let mut dropped: HashSet<i32> = literal_ids.clone();
            dropped.insert(hash_id);
            let mut kept: Vec<StructuredStatement> = vec![rewritten.clone()];
            if !absorbed_tail {
                kept.extend(tail.iter().cloned());
            }
            if kept
                .iter()
                .flat_map(|statement| StructuredExpressionWalk::all(statement))
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if dropped.contains(id))
                })
            {
                index += 1;
                continue;
            }

            let remove_end = if absorbed_tail { items.len() } else { end + 1 };
            items.drain(tree..remove_end);
            items.insert(tree, rewritten);
            // 哈希定义与分发局部的占位一起删（它们只为分发服务）。
            items.remove(index);
            items.retain(|statement| {
                !(Self::is_placeholder(statement)
                    && Self::assign_local_id(statement).is_some_and(|id| literal_ids.contains(&id)))
            });
            changed = true;
            index += 1;
        }

        if changed {
            StructuredStatementFactory::block(items)
        } else {
            block.clone()
        }
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
    ) -> StructuredStatement {
        StructuredRewrite::map_blocks(statement, &|inner| Self::rewrite_block(inner, counts))
    }

    fn is_placeholder(statement: &StructuredStatement) -> bool {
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
        matches!(target.kind, SemanticExpressionKind::Local { .. })
            && matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty()
            )
    }

    fn assign_local_id(statement: &StructuredStatement) -> Option<i32> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn occurrences(statement: &StructuredStatement, local_id: i32) -> i32 {
        StructuredExpressionWalk::all(statement)
            .iter()
            .filter(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
            .count() as i32
    }

    /// <param name="tail">分发树后面的语句：落出树的那条路接着执行它们。</param>
    /// <param name="absorb_tail">尾巴只有一段会走到时并进那一段（否则留在 switch 后面）。</param>
    fn try_build(
        region: &[StructuredStatement],
        tail: &[StructuredStatement],
        absorb_tail: bool,
        decider: &Decider,
        counts: &IndexMap<i32, i32>,
        result: &mut StructuredStatement,
        absorbed_tail: &mut bool,
    ) -> bool {
        *result = region[0].clone();
        *absorbed_tail = false;
        let tree = StructuredStatementFactory::block(
            region
                .iter()
                .map(|statement| Self::expand_selects(statement, decider)),
        );
        let mut literals: IndexMap<String, Arc<SemanticExpression>> = IndexMap::new();
        let mut constants: HashSet<u32> = HashSet::new();
        if !Self::collect_atoms(&tree, decider, &mut literals, &mut constants)
            || literals.len() < 2
            || Self::writes_subject(&tree, &decider.subject)
        {
            return false;
        }

        // 每个字面量：哈希取它的 FNV-1a，s 等于它。
        let mut cases: Vec<(String, Run)> = Vec::new();
        for literal in literals.keys().cloned().collect::<Vec<_>>() {
            let run = Self::prune(
                Self::simulate(
                    &tree,
                    decider,
                    &Input {
                        hash: Self::fnv(&literal),
                        literal: Some(literal.clone()),
                    },
                ),
                &tree,
                counts,
            );
            if run.failed || !run.confirmed {
                return false;
            }

            cases.push((literal, run));
        }

        // 默认：每段哈希的代表值、s 不等于任何字面量，必须都走到同一处。
        let mut fallback: Option<Run> = None;
        for hash in Self::representatives(&constants) {
            let run = Self::prune(
                Self::simulate(
                    &tree,
                    decider,
                    &Input {
                        hash,
                        literal: None,
                    },
                ),
                &tree,
                counts,
            );
            if run.failed {
                return false;
            }

            match &fallback {
                None => fallback = Some(run),
                Some(existing) => {
                    if !Self::same_leaf(existing, &run, tail) {
                        return false;
                    }
                }
            }
        }

        // 叶子里跳出外层循环的 break 换进 switch 之后会变成跳出 switch：有就不改。
        let Some(fallback) = fallback else {
            return false;
        };
        if cases
            .iter()
            .map(|item| &item.1)
            .chain(std::iter::once(&fallback))
            .any(|run| run.body.iter().any(Self::has_free_break))
        {
            return false;
        }

        let mut sections: Vec<(Vec<String>, Run)> = Vec::new();
        for (literal, run) in cases {
            if let Some(position) = sections
                .iter()
                .position(|section| Self::same_leaf(&section.1, &run, tail))
            {
                sections[position].0.push(literal);
            } else {
                sections.push((vec![literal], run));
            }
        }

        // 分发之后的公共尾巴只有一段会走到（别的段与默认都已离开）：并进那一段，不必留在 switch 后面、也不抄。
        let falling: Vec<usize> = sections
            .iter()
            .enumerate()
            .filter(|(_, section)| !section.1.exited)
            .map(|(index, _)| index)
            .collect();
        if absorb_tail
            && !tail.is_empty()
            && fallback.exited
            && falling.len() == 1
            && !tail.iter().any(Self::has_free_break)
        {
            let target = falling[0];
            sections[target].1.body.extend(tail.iter().cloned());
            sections[target].1.exited = StructuredContinuation::ends_with_transfer(
                &StructuredStatementFactory::block(tail.iter().cloned()),
            );
            *absorbed_tail = true;
        }

        let evidence = region[0].evidence().clone();
        *result = StructuredStatement::Switch {
            selector: decider.subject.clone(),
            cases: Arc::from(
                sections
                    .iter()
                    .map(|(labels, run)| StructuredStatement::SwitchCase {
                        matches: Arc::from(
                            labels
                                .iter()
                                .map(|label| {
                                    (**literals.get(label).expect("literal collected above"))
                                        .clone()
                                })
                                .collect::<Vec<_>>(),
                        ),
                        body: Box::new(Self::section(run, &evidence)),
                        evidence: evidence.clone(),
                        includes_default: false,
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(if fallback.body.is_empty() && !fallback.exited {
                StructuredStatementFactory::block(Vec::<StructuredStatement>::new())
            } else {
                Self::section(&fallback, &evidence)
            }),
            evidence: evidence.clone(),
        };
        true
    }

    /// 叶子里按 `s == L` 选值的一句（UniverseDialog：`case H: return (name == "Sports Car") ? "car.sports_car" : null;`，
    /// MenuSettings：`num = (code == "zh-TW") ? 11 : 0;`）展开成 `if (s == L) { …a… } else { …b… }`：clang 把「确认之后进 case 体、
    /// 否则落到默认」合成了一次 csel。两臂是寄存器里已经算好的值（没有调用），只求值一臂不改行为；展开后模拟照常按决策节点走。
    /// 只在分发树的副本上展开，建不成 switch 时原树不动。
    fn expand_selects(statement: &StructuredStatement, decider: &Decider) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => StructuredStatementFactory::block(
                statements_of(statement)
                    .iter()
                    .map(|child| Self::expand_selects(child, decider)),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::expand_selects(then, decider)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::expand_selects(otherwise, decider))),
                evidence: evidence.clone(),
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
                                body: Box::new(Self::expand_selects(body, decider)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::expand_selects(default, decider)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Semantic {
                statement: semantic,
                evidence: outer_evidence,
            } => {
                let selects: Vec<Arc<SemanticExpression>> =
                    SemanticExpressionWalk::all_statement(semantic)
                        .into_iter()
                        .filter(|node| {
                            matches!(
                                &node.kind,
                                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                    if name.as_ref() == "ssa.select" && arguments.len() == 3
                            )
                        })
                        .collect();
                // 确认的结果直接当值（`cset`：MenuSettings 的 `num = (code == "fr")`，case 值恰是 1、默认是 0）：同样展开，两臂各是 1 / 0。
                // 常数按写进去的位置定型：赋值按目标的类型（int 局部写 1 不写 true），return 按比较本身的类型（发射时按方法的返回类型落成 true / 1）。
                if selects.is_empty()
                    && let Some((compare, ty)) = Self::confirmation_value(semantic, decider)
                {
                    let flag = |value: i64| -> StructuredStatement {
                        let constant: Arc<SemanticExpression> =
                            Arc::new(SemanticExpression::constant(
                                ConstValue::I64(value),
                                ty.clone(),
                                compare.evidence.clone(),
                            ));
                        let rebuilt = match &semantic.kind {
                            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: constant.clone(),
                                },
                                evidence: semantic.evidence.clone(),
                            },
                            SemanticStatementKind::Return { .. } => SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: Some(constant.clone()),
                                },
                                evidence: semantic.evidence.clone(),
                            },
                            other => SemanticStatement {
                                kind: other.clone(),
                                evidence: semantic.evidence.clone(),
                            },
                        };
                        StructuredStatementFactory::block(vec![StructuredStatement::Semantic {
                            statement: rebuilt,
                            evidence: outer_evidence.clone(),
                        }])
                    };
                    return StructuredStatement::If {
                        condition: compare.clone(),
                        then: Box::new(flag(1)),
                        otherwise: Some(Box::new(flag(0))),
                        evidence: outer_evidence.clone(),
                    };
                }

                if selects.len() != 1 {
                    return statement.clone();
                }
                let select = selects[0].clone();
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind
                else {
                    return statement.clone();
                };
                if Self::string_compare(&arguments[0], decider).is_none()
                    || !Self::is_pure_arm(&arguments[1])
                    || !Self::is_pure_arm(&arguments[2])
                {
                    return statement.clone();
                }

                // 引用类型的选择里整数 0 那臂就是空引用（`csel x0, x20, xzr`），写成 null 才与默认那句 `return null` 对得上。
                let arm = |value: &SemanticExpression| -> StructuredStatement {
                    let mapped = SemanticExpressionMap::map_statement(semantic, &|node| {
                        if matches!(
                            &node.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "ssa.select" && arguments.len() == 3
                        ) && matches!(select.ty, TypeConstraint::ManagedReference { .. })
                            && matches!(
                                &value.kind,
                                SemanticExpressionKind::Constant {
                                    value: ConstValue::Bool(_)
                                        | ConstValue::Char(_)
                                        | ConstValue::I8(_)
                                        | ConstValue::I16(_)
                                        | ConstValue::I32(_)
                                        | ConstValue::I64(_)
                                        | ConstValue::U8(_)
                                        | ConstValue::U16(_)
                                        | ConstValue::U32(_)
                                        | ConstValue::U64(_)
                                        | ConstValue::F32(_)
                                        | ConstValue::F64(_)
                                        | ConstValue::Type(_)
                                        | ConstValue::Undef
                                        | ConstValue::Other(_),
                                    ..
                                }
                            )
                            && SemanticConstants::try_int64(value) == Some(0)
                        {
                            Arc::new(SemanticExpression::constant(
                                ConstValue::Null,
                                select.ty.clone(),
                                value.evidence.clone(),
                            ))
                        } else if matches!(
                            &node.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "ssa.select" && arguments.len() == 3
                        ) {
                            Arc::new(value.clone())
                        } else {
                            node
                        }
                    });
                    StructuredStatementFactory::block(vec![StructuredStatement::Semantic {
                        statement: mapped,
                        evidence: outer_evidence.clone(),
                    }])
                };
                StructuredStatement::If {
                    condition: Arc::new(arguments[0].clone()),
                    then: Box::new(arm(&arguments[1])),
                    otherwise: Some(Box::new(arm(&arguments[2]))),
                    evidence: outer_evidence.clone(),
                }
            }
            other => other.clone(),
        }
    }

    /// 整句的值就是对选择子的一次字符串确认：`x = (s == L)` / `return s == L`；带上展开后 1 / 0 该用的类型。
    fn confirmation_value(
        statement: &SemanticStatement,
        decider: &Decider,
    ) -> Option<(Arc<SemanticExpression>, TypeConstraint)> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if Self::string_compare(value, decider).is_some() =>
            {
                Some((value.clone(), target.ty.clone()))
            }
            SemanticStatementKind::Return { value: Some(value) }
                if Self::string_compare(value, decider).is_some() =>
            {
                Some((value.clone(), value.ty.clone()))
            }
            _ => None,
        }
    }

    /// 选择的一臂：常量、局部、形参、字段读与它们的运算（寄存器里已算好的值，没有调用）。
    fn is_pure_arm(value: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                )
            })
    }

    fn section(run: &Run, evidence: &EvidenceSet) -> StructuredStatement {
        let mut items: Vec<StructuredStatement> = run.body.clone();
        if !run.exited {
            items.push(StructuredStatement::Break {
                evidence: evidence.clone(),
            });
        }
        StructuredStatementFactory::block(items)
    }

    /// 两次模拟落到同样的叶子：执行到的语句逐句结构相同（尾巴复制给每片叶子各抄了一份 `return s`）、落出与否相同。
    /// 一条落出树、一条在树里就离开了的，把落出的那条接着走的尾巴算上再比：哈希 switch 里每个 case 确认不中时各抄了一份
    /// `return s`，一个哈希也没对上的那条路落出 switch 才走到原来那一句（g2 LocalizeSlingshotUpgradeName）。
    fn same_leaf(left: &Run, right: &Run, tail: &[StructuredStatement]) -> bool {
        if left.exited == right.exited {
            Self::same_statements(&left.body, &right.body)
        } else {
            Self::same_statements(&Self::continued(left, tail), &Self::continued(right, tail))
        }
    }

    fn same_statements(left: &[StructuredStatement], right: &[StructuredStatement]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right.iter())
                .all(|(a, b)| StructuralEquality::equal_structured(a, b))
    }

    /// 这条路到离开为止执行的语句：落出树的接着走尾巴，到第一句必然转移的为止。尾巴里没有转移时（接到树外面去了）什么也不接——
    /// 没有以转移收尾，和在树里就离开的那条怎么也对不上。
    fn continued(run: &Run, tail: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let mut items: Vec<StructuredStatement> = run.body.clone();
        if run.exited {
            return items;
        }
        // C# `tail.Take(tail.FindIndex(AlwaysTransfers) + 1)`：没有转移句时 FindIndex 为 -1，Take(0) 什么也不接。
        if let Some(at) = tail
            .iter()
            .position(StructuredContinuation::always_transfers)
        {
            items.extend(tail[..=at].iter().cloned());
        }
        items
    }

    /// 比较常数把 32 位哈希切成若干段：每个常数、它两侧各一个值，加上两端（0 也是 s 为 null 时的哈希）。
    fn representatives(constants: &HashSet<u32>) -> Vec<u32> {
        let mut values: BTreeSet<u32> = BTreeSet::new();
        values.insert(0);
        values.insert(u32::MAX);
        for constant in constants.iter() {
            values.insert(*constant);
            values.insert(constant.wrapping_sub(1));
            values.insert(constant.wrapping_add(1));
        }

        values.into_iter().collect()
    }

    /// Roslyn 的 ComputeStringHash：FNV-1a，逐个 UTF-16 码元。
    fn fnv(text: &str) -> u32 {
        let mut hash: u32 = 2166136261;
        for unit in text.encode_utf16() {
            hash = ((unit as u32) ^ hash).wrapping_mul(16777619);
        }

        hash
    }

    /// 走一遍树里的决策节点，收下所有原子：字符串字面量与哈希比较常数。决策节点里有别的条件（不只读 h / s）就不是这种树。
    /// 决策节点只看「条件全由原子组成」的 if 与选择子是哈希的 switch；别的语句当作叶子里的普通语句。
    fn collect_atoms(
        statement: &StructuredStatement,
        decider: &Decider,
        literals: &mut IndexMap<String, Arc<SemanticExpression>>,
        constants: &mut HashSet<u32>,
    ) -> bool {
        match statement {
            StructuredStatement::Block { .. } => statements_of(statement)
                .iter()
                .all(|child| Self::collect_atoms(child, decider, literals, constants)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } if Self::is_decision(condition, decider) => {
                Self::atoms(condition, decider, literals, constants);
                Self::collect_atoms(then, decider, literals, constants)
                    && otherwise.as_ref().is_none_or(|other| {
                        Self::collect_atoms(other, decider, literals, constants)
                    })
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } if decider.is_hash(selector) => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                        continue;
                    };
                    for matched in matches.iter() {
                        let Some(value) = Self::try_hash_constant(matched) else {
                            return false;
                        };
                        constants.insert(value);
                    }

                    if !Self::collect_atoms(body, decider, literals, constants) {
                        return false;
                    }
                }

                Self::collect_atoms(default, decider, literals, constants)
            }
            _ => {
                match Self::dispatch_assignment(statement, decider) {
                    Some((_, Some(constant))) => {
                        if let SemanticExpressionKind::Constant {
                            value: ConstValue::Str(literal),
                            ..
                        } = &constant.kind
                        {
                            literals.entry(literal.to_string()).or_insert(constant);
                        }
                        return true;
                    }
                    Some((_, None)) => return true,
                    None => {}
                }

                // 叶子里的语句不能再读哈希（读了就说明它不只是分发用的）。
                !StructuredExpressionWalk::all(statement)
                    .iter()
                    .any(|node| decider.is_hash(node))
            }
        }
    }

    /// 给分发字面量局部赋值：`x8 = "zh-TW"`（Constant 为那个字面量）或占位（Constant 为空）。
    fn dispatch_assignment(
        statement: &StructuredStatement,
        decider: &Decider,
    ) -> Option<(i32, Option<Arc<SemanticExpression>>)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        if !decider.literals.contains(id) {
            return None;
        }

        match &value.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            } => Some((*id, Some(value.clone()))),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty() => {
                Some((*id, None))
            }
            _ => None,
        }
    }

    /// 分发字面量局部：在哈希之后的语句里只被赋字符串常量或占位、只作为确认 `s == x` 的一侧被读、整个体里别处不出现。
    fn dispatch_literals(
        statements: &[StructuredStatement],
        subject: &Arc<SemanticExpression>,
        counts: &IndexMap<i32, i32>,
    ) -> HashSet<i32> {
        let mut assigned: HashMap<i32, i32> = HashMap::new();
        let mut compared: HashMap<i32, i32> = HashMap::new();
        let mut with_literal: HashSet<i32> = HashSet::new();
        for statement in statements {
            Self::dispatch_visit(
                statement,
                subject,
                &mut assigned,
                &mut compared,
                &mut with_literal,
            );
        }

        let mut occurrences: HashMap<i32, i32> = HashMap::new();
        for expression in statements
            .iter()
            .flat_map(|statement| StructuredExpressionWalk::all(statement))
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                *occurrences.entry(*id).or_insert(0) += 1;
            }
        }

        with_literal
            .into_iter()
            .filter(|id| {
                let compared_count = compared.get(id).copied().unwrap_or(0);
                let occurrence_count = occurrences.get(id).copied().unwrap_or(0);
                compared_count > 0
                    && occurrence_count == assigned.get(id).copied().unwrap_or(0) + compared_count
                    && counts.get(id).copied().unwrap_or(0) == occurrence_count
            })
            .collect()
    }

    fn dispatch_visit(
        statement: &StructuredStatement,
        subject: &Arc<SemanticExpression>,
        assigned: &mut HashMap<i32, i32>,
        compared: &mut HashMap<i32, i32>,
        with_literal: &mut HashSet<i32>,
    ) {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    semantic @ SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if Self::is_dispatch_literal_assign(semantic) => {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return;
                };
                *assigned.entry(*id).or_insert(0) += 1;
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Str(_),
                        ..
                    }
                ) {
                    with_literal.insert(*id);
                }
            }
            StructuredStatement::Block { .. } => {
                for child in statements_of(statement) {
                    Self::dispatch_visit(child, subject, assigned, compared, with_literal);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                for local in Self::compared_locals(condition, subject) {
                    *compared.entry(local).or_insert(0) += 1;
                }

                Self::dispatch_visit(then, subject, assigned, compared, with_literal);
                if let Some(otherwise) = otherwise {
                    Self::dispatch_visit(otherwise, subject, assigned, compared, with_literal);
                }
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::dispatch_visit(body, subject, assigned, compared, with_literal);
                }
                Self::dispatch_visit(default, subject, assigned, compared, with_literal);
            }
            // 叶子里按 `s == x` 选值（clang 把确认与 case 体合成一次 csel）：选择条件里的确认也算；
            // 确认的结果直接当值（`n = (s == x8)` / `return s == x8`，cset）也算。
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => {
                for select in SemanticExpressionWalk::all_statement(semantic)
                    .into_iter()
                    .filter(|node| {
                        matches!(
                            &node.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "ssa.select" && arguments.len() == 3
                        )
                    })
                {
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind
                    else {
                        continue;
                    };
                    for local in Self::compared_locals(&arguments[0], subject) {
                        *compared.entry(local).or_insert(0) += 1;
                    }
                }

                let whole: Option<&SemanticExpression> = match &semantic.kind {
                    SemanticStatementKind::Assign { value, .. } => Some(value),
                    SemanticStatementKind::Return { value } => value.as_ref().map(|value| &**value),
                    _ => None,
                };
                if let Some(whole) = whole {
                    for local in Self::compared_locals(whole, subject) {
                        *compared.entry(local).or_insert(0) += 1;
                    }
                }
            }
            _ => {}
        }
    }

    fn is_dispatch_literal_assign(semantic: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            return false;
        };
        matches!(target.kind, SemanticExpressionKind::Local { .. })
            && (matches!(
                &value.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Str(_),
                    ..
                }
            ) || matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty()
            ))
    }

    /// 条件里以 `s == x` / `s != x` 形式出现、另一侧是局部的那些局部。
    fn compared_locals(
        condition: &SemanticExpression,
        subject: &Arc<SemanticExpression>,
    ) -> Vec<i32> {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                let mut found = Self::compared_locals(left, subject);
                found.extend(Self::compared_locals(right, subject));
                return found;
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                return Self::compared_locals(operand, subject);
            }
            _ => {}
        }

        let (left, right, _) = Self::string_operands(condition);
        let mut found: Vec<i32> = Vec::new();
        if let (Some(left), Some(right)) = (left, right) {
            if Decider::same_subject(&left, subject)
                && let SemanticExpressionKind::Local { id, .. } = &right.kind
            {
                found.push(*id);
            }

            if Decider::same_subject(&right, subject)
                && let SemanticExpressionKind::Local { id, .. } = &left.kind
            {
                found.push(*id);
            }
        }

        found
    }

    /// 字符串相等比较的两个操作数与是否为相等（不是这种比较时两侧为空）。
    fn string_operands(
        condition: &SemanticExpression,
    ) -> (
        Option<Arc<SemanticExpression>>,
        Option<Arc<SemanticExpression>>,
        bool,
    ) {
        // 比较结果再和 0 比（bool 按整数落下来）：`op_Equality(s, "x") == 0` 就是不等。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_false(right)
        {
            let parsed = Self::string_operands(left);
            if parsed.0.is_some() {
                let equal = if operator.as_ref() == "!=" {
                    parsed.2
                } else {
                    !parsed.2
                };
                return (parsed.0, parsed.1, equal);
            }
        }

        match &condition.kind {
            SemanticExpressionKind::Call {
                display_name,
                receiver,
                arguments,
                ..
            } if receiver.is_none() && arguments.len() == 2 => {
                if display_name.as_ref() == "op_Equality" {
                    (
                        Some(Arc::new(arguments[0].clone())),
                        Some(Arc::new(arguments[1].clone())),
                        true,
                    )
                } else if display_name.as_ref() == "op_Inequality" {
                    (
                        Some(Arc::new(arguments[0].clone())),
                        Some(Arc::new(arguments[1].clone())),
                        false,
                    )
                } else {
                    (None, None, false)
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if operator.as_ref() == "==" {
                    (Some(left.clone()), Some(right.clone()), true)
                } else if operator.as_ref() == "!=" {
                    (Some(left.clone()), Some(right.clone()), false)
                } else {
                    (None, None, false)
                }
            }
            _ => (None, None, false),
        }
    }

    fn is_false(constant: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return false;
        };
        matches!(value, ConstValue::Bool(false))
            || (!matches!(value, ConstValue::Str(_) | ConstValue::Bool(_))
                && SemanticConstants::try_int64(constant) == Some(0))
    }

    fn has_decision(statement: &StructuredStatement, decider: &Decider) -> bool {
        match statement {
            StructuredStatement::If { condition, .. } if Self::is_decision(condition, decider) => {
                true
            }
            StructuredStatement::Switch { selector, .. } if decider.is_hash(selector) => true,
            StructuredStatement::Block { .. } => statements_of(statement)
                .iter()
                .any(|child| Self::has_decision(child, decider)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_decision(then, decider)
                    || otherwise
                        .as_ref()
                        .is_some_and(|other| Self::has_decision(other, decider))
            }
            _ => false,
        }
    }

    fn is_decision(condition: &SemanticExpression, decider: &Decider) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                Self::is_decision(left, decider) && Self::is_decision(right, decider)
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::is_decision(operand, decider)
            }
            _ => {
                Self::hash_compare(condition, decider).is_some()
                    || Self::string_compare(condition, decider).is_some()
            }
        }
    }

    fn atoms(
        condition: &SemanticExpression,
        decider: &Decider,
        literals: &mut IndexMap<String, Arc<SemanticExpression>>,
        constants: &mut HashSet<u32>,
    ) {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                Self::atoms(left, decider, literals, constants);
                Self::atoms(right, decider, literals, constants);
                return;
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::atoms(operand, decider, literals, constants);
                return;
            }
            _ => {}
        }

        if let Some(hash) = Self::hash_compare(condition, decider) {
            constants.insert(hash.constant);
        } else if let Some(text) = Self::string_compare(condition, decider)
            && let (Some(literal), Some(constant)) = (text.literal, text.constant)
        {
            literals.entry(literal).or_insert(constant);
        }
    }

    /// `h op K`（或 `K op h`）：比较符已换成 h 在左边的写法，同时保留有符号/无符号语义。
    fn hash_compare(
        condition: &SemanticExpression,
        decider: &Decider,
    ) -> Option<HashCompareResult> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=") {
            return None;
        }

        let signed = matches!(
            &left.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Signed,
                ..
            }
        ) && matches!(
            &right.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Signed,
                ..
            }
        );
        if decider.is_hash(left)
            && let Some(value) = Self::try_hash_constant(right)
        {
            return Some(HashCompareResult {
                operator: operator.to_string(),
                constant: value,
                signed,
            });
        }

        if decider.is_hash(right)
            && let Some(value) = Self::try_hash_constant(left)
        {
            let flipped = match operator.as_ref() {
                "<" => ">",
                "<=" => ">=",
                ">" => "<",
                ">=" => "<=",
                same => same,
            };
            return Some(HashCompareResult {
                operator: flipped.to_string(),
                constant: value,
                signed,
            });
        }

        None
    }

    /// `s == "x"` / `s != "x"`（op_Equality / op_Inequality 调用或二元比较），另一侧也可以是分发字面量局部：
    /// 返回字面量（或那个局部）与是否为相等。
    fn string_compare(
        condition: &SemanticExpression,
        decider: &Decider,
    ) -> Option<StringCompareResult> {
        let (left, right, equal) = Self::string_operands(condition);
        let (left, right) = (left?, right?);
        let other: Arc<SemanticExpression> = if Decider::same_subject(&left, &decider.subject) {
            right.clone()
        } else if Decider::same_subject(&right, &decider.subject) {
            left.clone()
        } else {
            return None;
        };

        match &other.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(literal),
                ..
            } => Some(StringCompareResult {
                literal: Some(literal.to_string()),
                constant: Some(other.clone()),
                local: None,
                equal,
            }),
            SemanticExpressionKind::Local { id, .. } if decider.literals.contains(id) => {
                Some(StringCompareResult {
                    literal: None,
                    constant: None,
                    local: Some(*id),
                    equal,
                })
            }
            _ => None,
        }
    }

    fn try_hash_constant(expression: &SemanticExpression) -> Option<u32> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        if matches!(value, ConstValue::Str(_) | ConstValue::Bool(_)) {
            return None;
        }
        let raw = SemanticConstants::try_int64(expression)?;
        Some(raw as u32)
    }

    fn evaluate(
        condition: &SemanticExpression,
        decider: &Decider,
        input: &Input,
        run: &mut Run,
    ) -> Option<bool> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        {
            if operator.as_ref() == "&&" {
                let first = Self::evaluate(left, decider, input, run)?;
                return Some(first && Self::evaluate(right, decider, input, run) == Some(true));
            }
            if operator.as_ref() == "||" {
                let first = Self::evaluate(left, decider, input, run)?;
                return Some(first || Self::evaluate(right, decider, input, run) == Some(true));
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind
            && operator.as_ref() == "!"
        {
            return Self::evaluate(operand, decider, input, run).map(|inner| !inner);
        }

        if let Some(hash) = Self::hash_compare(condition, decider) {
            return Some(match hash.operator.as_str() {
                "<" => {
                    if hash.signed {
                        (input.hash as i32) < (hash.constant as i32)
                    } else {
                        input.hash < hash.constant
                    }
                }
                "<=" => {
                    if hash.signed {
                        (input.hash as i32) <= (hash.constant as i32)
                    } else {
                        input.hash <= hash.constant
                    }
                }
                ">" => {
                    if hash.signed {
                        (input.hash as i32) > (hash.constant as i32)
                    } else {
                        input.hash > hash.constant
                    }
                }
                ">=" => {
                    if hash.signed {
                        (input.hash as i32) >= (hash.constant as i32)
                    } else {
                        input.hash >= hash.constant
                    }
                }
                "==" => input.hash == hash.constant,
                _ => input.hash != hash.constant,
            });
        }

        if let Some(text) = Self::string_compare(condition, decider) {
            let literal = match &text.literal {
                Some(literal) => Some(literal.clone()),
                None => Self::resolve(run, text.local),
            };
            return Some(Self::compare(run, literal, input, text.equal));
        }

        None
    }

    /// 字符串比较的结果；真的比出相等时记下「确认过」。比的是此刻没赋过值的分发局部：这条路不是纯分发，失败。
    fn compare(run: &mut Run, literal: Option<String>, input: &Input, equal: bool) -> bool {
        let Some(literal) = literal else {
            run.failed = true;
            return false;
        };

        let matches = input.literal.as_deref() == Some(literal.as_str());
        run.confirmed |= matches;
        if equal { matches } else { !matches }
    }

    fn resolve(run: &Run, local: Option<i32>) -> Option<String> {
        local.and_then(|id| run.literals.get(&id).cloned())
    }

    /// 叶子里的死写：给只在分发树里出现的局部赋纯值、叶子后面再没读它。clang 把各 case 的值先放进同一个寄存器再统一选
    /// （UniverseDialog 的 `x20 = "car.sports_car"; return (name == x8) ? x20 : null;`），选不中那条路上那句赋值没人看，
    /// 不去掉它叶子就与默认对不上。
    fn prune(mut run: Run, tree: &StructuredStatement, counts: &IndexMap<i32, i32>) -> Run {
        let mut in_tree: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(tree) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *in_tree.entry(*id).or_insert(0) += 1;
            }
        }

        let mut index = run.body.len();
        while index > 0 {
            index -= 1;
            let dead_local = Self::dead_write_local(
                &run.body[index],
                &run.body[(index + 1)..],
                counts,
                &in_tree,
            );
            if dead_local {
                run.body.remove(index);
            }
        }

        run
    }

    fn dead_write_local(
        statement: &StructuredStatement,
        following: &[StructuredStatement],
        counts: &IndexMap<i32, i32>,
        in_tree: &HashMap<i32, i32>,
    ) -> bool {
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
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        Self::is_pure_arm(value)
            && counts.get(id).copied().unwrap_or(0) == in_tree.get(id).copied().unwrap_or(0)
            && !following
                .iter()
                .flat_map(|item| StructuredExpressionWalk::all(item))
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id: other, .. } if other == id)
                })
    }

    fn simulate(tree: &StructuredStatement, decider: &Decider, input: &Input) -> Run {
        let mut run = Run::default();
        Self::execute(tree, decider, input, &mut run, false);
        run
    }

    /// 执行一句：决策节点按输入选分支；别的语句收进叶子（收过之后再遇到决策节点就不是纯分发树，失败）。
    /// 返回之后是否还继续往下执行（落出 / 遇到转移）。
    fn execute(
        statement: &StructuredStatement,
        decider: &Decider,
        input: &Input,
        run: &mut Run,
        in_switch: bool,
    ) -> bool {
        if run.failed || run.exited {
            return false;
        }

        match statement {
            StructuredStatement::Block { .. } => {
                for child in statements_of(statement) {
                    if !Self::execute(child, decider, input, run, in_switch) {
                        return false;
                    }
                }

                true
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } if Self::is_decision(condition, decider) => {
                if !Self::pure_assignments_only(&run.body) {
                    run.failed = true;
                    return false;
                }
                let Some(taken) = Self::evaluate(condition, decider, input, run) else {
                    run.failed = true;
                    return false;
                };

                if taken {
                    Self::execute(then, decider, input, run, in_switch)
                } else {
                    match otherwise {
                        Some(otherwise) => Self::execute(otherwise, decider, input, run, in_switch),
                        None => true,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } if decider.is_hash(selector) => {
                if !run.body.is_empty() {
                    run.failed = true;
                    return false;
                }

                let chosen = cases
                    .iter()
                    .find_map(|item| {
                        let StructuredStatement::SwitchCase { matches, body, .. } = item else {
                            return None;
                        };
                        matches
                            .iter()
                            .any(|matched| Self::try_hash_constant(matched) == Some(input.hash))
                            .then_some(body.as_ref())
                    })
                    .unwrap_or(default.as_ref());
                // 分支里的 break 是离开这个 switch：之后接着执行 switch 后面的语句。
                Self::execute(chosen, decider, input, run, true);
                if run.failed || (run.exited && !run.left_switch) {
                    return false;
                }

                run.left_switch = false;
                run.exited = false;
                true
            }
            StructuredStatement::Break { .. } if in_switch => {
                run.exited = true;
                run.left_switch = true;
                false
            }
            _ => {
                if StructuredContinuation::is_invisible(statement)
                    || matches!(
                        statement,
                        StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign { value, .. },
                                ..
                            },
                            ..
                        } if matches!(
                            &value.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if name.as_ref() == "Uninitialized"
                        )
                    )
                {
                    return true;
                }

                if let Some((local, constant)) = Self::dispatch_assignment(statement, decider) {
                    match &constant {
                        Some(constant)
                            if matches!(
                                &constant.kind,
                                SemanticExpressionKind::Constant {
                                    value: ConstValue::Str(_),
                                    ..
                                }
                            ) =>
                        {
                            let SemanticExpressionKind::Constant {
                                value: ConstValue::Str(literal),
                                ..
                            } = &constant.kind
                            else {
                                unreachable!("checked above")
                            };
                            run.literals.insert(local, literal.to_string());
                        }
                        _ => {
                            run.literals.remove(&local);
                        }
                    }

                    return true;
                }

                run.body.push(statement.clone());
                if StructuredContinuation::always_transfers(statement) {
                    run.exited = true;
                    return false;
                }

                true
            }
        }
    }

    /// 决策之前已收进叶子的只是纯的局部赋值：两臂都会执行它们，与决策的先后无关（UniverseDialog 每个桶里先把 case 的值放进 x20、
    /// 再按 `name == x8` 选）。决策条件只读哈希、选择子与分发字面量局部，这几样都进不了叶子里的赋值（读写哈希的叶子、写选择子的树不收，
    /// 给分发字面量局部的赋值不进叶子），条件不会读到它们。别的语句（调用、存储）之后再决策就不是纯分发树。
    fn pure_assignments_only(body: &[StructuredStatement]) -> bool {
        body.iter().all(|statement| {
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
            matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::is_pure_arm(value)
        })
    }

    /// 不在内层循环 / switch 里的 break（跳的是这棵树外面的循环）。
    fn has_free_break(statement: &StructuredStatement) -> bool {
        FreeJumps::of(statement).break_
    }

    fn writes_subject(tree: &StructuredStatement, subject: &SemanticExpression) -> bool {
        match &subject.kind {
            SemanticExpressionKind::Local { id, .. } => Self::writes(tree, *id),
            SemanticExpressionKind::Parameter { index, .. } => {
                Self::structured_parameter_writes(tree, *index)
            }
            _ => true,
        }
    }

    fn writes(statement: &StructuredStatement, local_id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target, ..
                            },
                        ..
                    },
                ..
            } => matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id),
            StructuredStatement::Block { .. } => statements_of(statement)
                .iter()
                .any(|child| Self::writes(child, local_id)),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::assign_target_local(initializer, local_id)
                    || extra_initializers
                        .iter()
                        .any(|extra| Self::assign_target_local(extra, local_id))
                    || Self::assign_target_local(iterator, local_id)
                    || extra_iterators
                        .iter()
                        .any(|extra| Self::assign_target_local(extra, local_id))
                    || Self::writes(body, local_id)
            }
            StructuredStatement::ForEach { item, body, .. } => {
                item.as_ref().is_some_and(|item| {
                    matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                }) || Self::writes(body, local_id)
            }
            StructuredStatement::Using {
                resource, body, ..
            } => {
                matches!(&resource.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    || Self::writes(body, local_id)
            }
            StructuredStatement::Try { .. } => {
                statement.try_all_catches().iter().any(|clause| {
                    clause.exception.as_ref().is_some_and(|exception| {
                        matches!(&exception.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
                }) || StructuredBlocks::children(statement)
                    .iter()
                    .any(|child| Self::writes(child, local_id))
            }
            _ => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::writes(child, local_id)),
        }
    }

    fn assign_target_local(statement: &SemanticStatement, local_id: i32) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
    }

    fn assign_target_parameter(statement: &SemanticStatement, index: i32) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        matches!(&target.kind, SemanticExpressionKind::Parameter { index: idx, .. } if *idx == index)
    }

    fn structured_parameter_writes(statement: &StructuredStatement, index: i32) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => Self::assign_target_parameter(semantic, index),
            StructuredStatement::Block { .. } => statements_of(statement)
                .iter()
                .any(|child| Self::structured_parameter_writes(child, index)),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::assign_target_parameter(initializer, index)
                    || extra_initializers
                        .iter()
                        .any(|extra| Self::assign_target_parameter(extra, index))
                    || Self::assign_target_parameter(iterator, index)
                    || extra_iterators
                        .iter()
                        .any(|extra| Self::assign_target_parameter(extra, index))
                    || Self::structured_parameter_writes(body, index)
            }
            _ => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::structured_parameter_writes(child, index)),
        }
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
