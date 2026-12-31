//! Port of `Khymics.Decompiler/Structuring/StructuredMergedReturnSplitPass.cs` (564 lines):
//! 合并掉的返回拆回去：源码 `for (i = 0; i < n; i++) { if (P(i)) return true; } return false;`，clang 把两个
//! 返回块并成一个、返回值并成出口测试顺手算出的布尔（`flag = i < n`），两条出口边都跳到 `return flag`。
//! 结构化出来是 `while (true) { flag = i < n; if (i >= n || P(i)) break; i++; } return flag;`
//! （SafeAreaFailTrigger.IsInsideAnySafeArea、UIButton.IsPointerInsideButton、Level / SlotMachineObject / DailyRewardsManager……）。
//!
//! 每个 break 处 flag 的值都由路径上的测试定下时拆回源码的形状：第一个直接写在体里的 `if (c) break;` 仍是出口、
//! 循环后返回它那里的值，其余出口就地 `return` 各自的常量；flag 的赋值删掉。定值只用三样：
//! 测 flag 本身、测赋给它的那个比较（或其反面）、已经走过的这些测试的反面。`if (a || b) break;` 整体定不下时
//! 拆成两个出口（短路求值次序不变）。删赋值的前提：值只读寄存器；或者它紧挨着的那次读 flag 换成它本身（求值挪过去，
//! 不多不少）；或者紧挨着的条件第一个求值的就是同一个比较、里面的调用 / 访存出自同一条机器指令（降层把一次比较复制给了
//! cset 和分支）。flag 在别处出现、某个出口定不下、体里有 goto / 标签 / try 都不动。判据只看数据流与路径条件，
//! 不绑类型名、方法名或 Unity 版本。
//!
//! NOTE(port): C# `Splitter.exits` 以 `ReferenceEqualityComparer` 按新建 `Break` 节点的引用身份建字典。
//! Rust 侧 `StructuredStatement` 按值搬运、无稳定节点身份，故每个出口标记在 evidence 上盖一枚带递增序号的
//! 证据（规则 `merged-return-split.marker`），`Exits` 按序号认领、`main` 那枚事后剥掉该证据；
//! 其余逻辑逐字对应。

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreExprMap,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// 出口标记的证据规则（见文件头 NOTE(port)）。
const MARKER_RULE: &str = "merged-return-split.marker";

fn marker_evidence(base: &EvidenceSet, id: u64) -> EvidenceSet {
    base.union(&EvidenceSet::new([EvidenceRef::new(
        EvidenceSourceKind::Derived,
        EvidenceConfidence::Fact,
        MARKER_RULE,
        id.to_string(),
    )]))
}

fn marker_id(evidence: &EvidenceSet) -> Option<u64> {
    evidence
        .items()
        .iter()
        .find(|item| item.rule_id.as_ref() == MARKER_RULE)
        .and_then(|item| item.note.parse::<u64>().ok())
}

fn strip_marker(evidence: &EvidenceSet) -> EvidenceSet {
    EvidenceSet::new(
        evidence
            .items()
            .iter()
            .filter(|item| item.rule_id.as_ref() != MARKER_RULE)
            .cloned(),
    )
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn block_statements(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn block_evidence(statement: &StructuredStatement) -> EvidenceSet {
    statement.evidence().clone()
}

fn make_block(items: Vec<StructuredStatement>, evidence: EvidenceSet) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

/// C# `StructuredMergedReturnSplitPass : IStructuredResugaringPass`。
pub struct StructuredMergedReturnSplitPass;

impl Default for StructuredMergedReturnSplitPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredMergedReturnSplitPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredMergedReturnSplitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        Box::new(Self::block(&body, &counts))
    }
}

impl StructuredMergedReturnSplitPass {
    fn block(block: &StructuredStatement, counts: &IndexMap<i32, i32>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return Self::statement(block, counts);
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            let original = &statements[index];
            let statement = Self::statement(original, counts);
            changed |= !std::ptr::eq(&statement, original) && statement != *original;
            let mut next = index + 1;
            while next < statements.len() && StructuredContinuation::is_invisible(&statements[next])
            {
                next += 1;
            }
            let split_candidate = (|| {
                let StructuredStatement::While { condition, .. } = &statement else {
                    return None;
                };
                if !matches!(
                    &condition.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(true),
                        ..
                    }
                ) {
                    return None;
                }
                if next >= statements.len() {
                    return None;
                }
                let next_cloned = statements[next].clone();
                let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Return {
                                    value: Some(return_value),
                                },
                            ..
                        },
                    ..
                } = &next_cloned
                else {
                    return None;
                };
                let flag = local_id(return_value)?;
                if counts.get(&flag).copied().unwrap_or(0)
                    != StructuredExpressionWalk::count_locals(&statement)
                        .get(&flag)
                        .copied()
                        .unwrap_or(0)
                        + 1
                {
                    return None;
                }
                let mut splitter = Splitter::new(flag);
                let (split, exit_value) = splitter.try_split(&statement)?;
                Some((split, exit_value, flag))
            })();
            if let Some((split, exit_value, _flag)) = split_candidate {
                output.push(split);
                output.extend(statements[index + 1..next].iter().cloned());
                // exit with { Statement = returned with { Value = exitValue } }
                let exit_stmt = &statements[next];
                if let StructuredStatement::Semantic {
                    evidence: exit_evidence,
                    ..
                } = exit_stmt
                {
                    let returned = match &exit_stmt {
                        StructuredStatement::Semantic { statement, .. } => statement.clone(),
                        _ => unreachable!(),
                    };
                    let new_returned = SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(exit_value),
                        },
                        evidence: returned.evidence.clone(),
                    };
                    output.push(StructuredStatement::Semantic {
                        statement: new_returned,
                        evidence: exit_evidence.clone(),
                    });
                } else {
                    output.push(exit_stmt.clone());
                }
                index = next + 1;
                changed = true;
                continue;
            }
            output.push(statement);
            index += 1;
        }
        if changed {
            make_block(output, evidence.clone())
        } else {
            block.clone()
        }
    }

    fn statement(
        statement: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, counts),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_then = Self::block(then, counts);
                let new_else = otherwise
                    .as_ref()
                    .map(|else_block| Self::block(else_block, counts));
                if new_then == **then && new_else.as_ref() == otherwise.as_deref() {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then),
                        otherwise: new_else.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let new_body = Self::block(body, counts);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let new_body = Self::block(body, counts);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(new_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => {
                let new_body = Self::block(body, counts);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        extra_initializers: extra_initializers.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        extra_iterators: extra_iterators.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let new_body = Self::block(body, counts);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let new_body = Self::block(body, counts);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<(StructuredStatement, StructuredStatement)> = cases
                    .iter()
                    .map(|item| {
                        let body = match item {
                            StructuredStatement::SwitchCase { body, .. } => {
                                Self::block(body, counts)
                            }
                            _ => item.clone(),
                        };
                        (item.clone(), body)
                    })
                    .collect();
                let new_default = Self::block(default, counts);
                let unchanged = new_cases.iter().all(|(item, body)| {
                    matches!(item, StructuredStatement::SwitchCase { body: item_body, .. } if item_body.as_ref() == body)
                }) && new_default == **default;
                if unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(
                            new_cases
                                .into_iter()
                                .map(|(item, body)| match item {
                                    StructuredStatement::SwitchCase {
                                        matches,
                                        evidence: case_evidence,
                                        includes_default,
                                        ..
                                    } => StructuredStatement::SwitchCase {
                                        matches,
                                        body: Box::new(body),
                                        evidence: case_evidence,
                                        includes_default,
                                    },
                                    other => other,
                                })
                                .collect::<Vec<_>>(),
                        ),
                        default: Box::new(new_default),
                        evidence: evidence.clone(),
                    }
                }
            }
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
            } => {
                let new_body = Self::block(body, counts);
                let new_handler = Self::block(handler, counts);
                if new_body == **body && new_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(new_body),
                        handler: Box::new(new_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            _ => statement.clone(),
        }
    }
}

/// <summary>
/// 走到某一点时对 flag 知道的：<paramref name="Known"/> 是它的值；<paramref name="Same"/> 是最近一次赋给它、
/// 此刻再算还是同一个值的表达式（读的局部被写、或它要访存而中间有副作用就作废）；<paramref name="Fresh"/>：
/// 那次赋值之后还没走过别的语句；<paramref name="Pending"/>：那次赋值还没找到删掉的理由。
/// </summary>
#[derive(Clone)]
struct State {
    known: Option<bool>,
    same: Option<Arc<SemanticExpression>>,
    fresh: bool,
    pending: bool,
}

impl State {
    fn unknown() -> Self {
        Self {
            known: None,
            same: None,
            fresh: false,
            pending: false,
        }
    }
}

struct Splitter {
    flag: i32,
    exits: HashMap<u64, bool>,
    first: Option<u64>,
    next_marker: u64,
    handled: i32,
    failed: bool,
}

impl Splitter {
    fn new(flag: i32) -> Self {
        Self {
            flag,
            exits: HashMap::new(),
            first: None,
            next_marker: 0,
            handled: 0,
            failed: false,
        }
    }

    fn try_split(
        &mut self,
        loop_statement: &StructuredStatement,
    ) -> Option<(StructuredStatement, Arc<SemanticExpression>)> {
        let StructuredStatement::While { body, evidence, .. } = loop_statement else {
            return None;
        };
        let mut state = State::unknown();
        let body_items = block_statements(body);
        let (processed, _) = self.statements(&body_items, &mut state);
        if self.failed
            || state.pending
            || self.first.is_none()
            || self.handled
                != StructuredExpressionWalk::count_locals(loop_statement)
                    .get(&self.flag)
                    .copied()
                    .unwrap_or(0)
        {
            return None;
        }
        // 出口：第一个直接写在体里的 `if (c) break;`（循环条件那一处），没有就取第一个 break。
        let main = processed
            .iter()
            .filter_map(|item| {
                let StructuredStatement::If {
                    then, otherwise, ..
                } = item
                else {
                    return None;
                };
                if otherwise.is_some() {
                    return None;
                }
                let then_items = block_statements(then);
                if then_items.len() != 1 {
                    return None;
                }
                marker_id(then_items[0].evidence())
            })
            .find(|id| self.exits.contains_key(id))
            .or(self.first)?;
        let main_value = self.exits[&main];
        let split_items: Vec<StructuredStatement> = processed
            .iter()
            .map(|item| self.exits_rewrite(item, main))
            .collect();
        let split = StructuredStatement::While {
            condition: match loop_statement {
                StructuredStatement::While { condition, .. } => condition.clone(),
                _ => unreachable!(),
            },
            body: Box::new(make_block(split_items, block_evidence(body))),
            evidence: evidence.clone(),
        };
        Some((split, Self::bool_expr(main_value, evidence)))
    }

    fn bool_expr(value: bool, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(value),
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ))
    }

    /// <summary>出口之外的 break 换成 <c>return 常量</c>。</summary>
    fn exits_rewrite(&self, statement: &StructuredStatement, main: u64) -> StructuredStatement {
        if let Some(id) = marker_id(statement.evidence())
            && let Some(value) = self.exits.get(&id)
        {
            if id == main {
                return StructuredStatement::Break {
                    evidence: strip_marker(statement.evidence()),
                };
            }
            let evidence = statement.evidence().clone();
            return StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Self::bool_expr(*value, &evidence)),
                    },
                    evidence: evidence.clone(),
                },
                evidence,
            };
        }
        match statement {
            StructuredStatement::Block {
                statements,
                evidence,
            } => make_block(
                statements
                    .iter()
                    .map(|item| self.exits_rewrite(item, main))
                    .collect(),
                evidence.clone(),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.exits_rewrite(then, main)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.exits_rewrite(otherwise, main))),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn statements(
        &mut self,
        statements: &[StructuredStatement],
        state: &mut State,
    ) -> (Vec<StructuredStatement>, bool) {
        let mut output: Vec<StructuredStatement> = Vec::new();
        let mut falls_through = true;
        for statement in statements {
            if self.failed {
                return (output, falls_through);
            }
            if !falls_through || StructuredContinuation::is_invisible(statement) {
                output.push(statement.clone());
                continue;
            }
            falls_through = self.statement(statement, state, &mut output);
        }
        (output, falls_through)
    }

    /// <summary>处理一句，改写结果追加到 <paramref name="output"/>；返回它走完之后会不会落到下一句。</summary>
    fn statement(
        &mut self,
        statement: &StructuredStatement,
        state: &mut State,
        output: &mut Vec<StructuredStatement>,
    ) -> bool {
        // Semantic Assign flag
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
            && local_id(target) == Some(self.flag)
        {
            if self.mentions_expr(value) || state.pending {
                return self.fail();
            }
            self.handled += 1;
            let known = match &value.kind {
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(b),
                    ..
                } => Some(*b),
                _ => None,
            };
            let pending = !Self::register_only(value);
            *state = State {
                known,
                same: Some(value.clone()),
                fresh: true,
                pending,
            };
            return true;
        }
        match statement {
            StructuredStatement::Break { evidence } => {
                if state.known.is_none() || state.pending {
                    return self.fail();
                }
                let known = state.known.unwrap();
                output.push(self.exit(evidence.clone(), known));
                false
            }
            StructuredStatement::Continue { .. } => {
                if state.pending {
                    return self.fail();
                }
                output.push(statement.clone());
                false
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } if otherwise.is_none()
                && matches!(&**then, StructuredStatement::Block { statements, .. } if statements.len() == 1 && matches!(statements[0], StructuredStatement::Break { .. })) =>
            {
                self.guard(condition, statement, state, output);
                true
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_known = self
                    .decide(condition, true, state.same.as_ref())
                    .or(state.known);
                let else_known = self
                    .decide(condition, false, state.same.as_ref())
                    .or(state.known);
                let condition_rewritten = self.read(condition, state);
                *state = Self::after_condition(state.clone(), condition);
                let mut then_state = state.clone();
                then_state.known = then_known;
                let mut otherwise_state = state.clone();
                otherwise_state.known = else_known;
                let then_items = block_statements(then);
                let (then_body, then_falls) = self.statements(&then_items, &mut then_state);
                let mut else_falls = true;
                let mut else_body: Option<Vec<StructuredStatement>> = None;
                if let Some(else_block) = otherwise {
                    let else_items = block_statements(else_block);
                    let (body, falls) = self.statements(&else_items, &mut otherwise_state);
                    else_body = Some(body);
                    else_falls = falls;
                }
                output.push(StructuredStatement::If {
                    condition: condition_rewritten,
                    then: Box::new(make_block(then_body, block_evidence(then))),
                    otherwise: else_body.map(|body| {
                        Box::new(make_block(
                            body,
                            otherwise
                                .as_ref()
                                .map(|else_block| block_evidence(else_block))
                                .unwrap_or_else(|| evidence.clone()),
                        ))
                    }),
                    evidence: evidence.clone(),
                });
                *state = match (then_falls, else_falls) {
                    (true, true) => Self::merge(&then_state, &otherwise_state),
                    (true, false) => then_state,
                    (false, true) => otherwise_state,
                    _ => state.clone(),
                };
                then_falls || else_falls
            }
            StructuredStatement::Block { .. } => {
                let items = block_statements(statement);
                let (nested, falls) = self.statements(&items, state);
                output.push(make_block(nested, block_evidence(statement)));
                falls
            }
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Switch { .. }
                if !self.mentions_statement(statement) && !Self::has_jumps(statement) =>
            {
                self.opaque(statement, state, output);
                true
            }
            StructuredStatement::Semantic { .. } if !self.mentions_statement(statement) => {
                self.opaque(statement, state, output);
                !StructuredContinuation::always_transfers(statement)
            }
            _ => self.fail(),
        }
    }

    /// <summary>
    /// <c>if (c) break;</c>：c 成立时 flag 的值就是这个出口的返回值，之后 c 不成立。整体定不下而 c 是 <c>a || b</c> 时，
    /// 拆成 <c>if (a) break; if (b) break;</c> 分别定（短路时 b 本来就只在 a 不成立时求值）。
    /// </summary>
    fn guard(
        &mut self,
        condition: &Arc<SemanticExpression>,
        guard: &StructuredStatement,
        state: &mut State,
        output: &mut Vec<StructuredStatement>,
    ) {
        let value = self
            .decide(condition, true, state.same.as_ref())
            .or(state.known);
        if value.is_none() {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &condition.kind
                && operator.as_ref() == "||"
            {
                let (left, right) = (left.clone(), right.clone());
                self.guard(&left, guard, state, output);
                if !self.failed {
                    self.guard(&right, guard, state, output);
                }
                return;
            }
            self.fail();
            return;
        }
        let value = value.unwrap();
        let after = self
            .decide(condition, false, state.same.as_ref())
            .or(state.known);
        let rewritten = self.read(condition, state);
        if self.failed {
            return;
        }
        // guard { Condition = rewritten, Then = [Exit(...)] }
        let StructuredStatement::If { then, evidence, .. } = guard else {
            return;
        };
        let then_items = block_statements(then);
        let exit_evidence = then_items
            .first()
            .map(|item| item.evidence().clone())
            .unwrap_or_else(|| evidence.clone());
        output.push(StructuredStatement::If {
            condition: rewritten,
            then: Box::new(make_block(
                vec![self.exit(exit_evidence, value)],
                block_evidence(then),
            )),
            otherwise: None,
            evidence: evidence.clone(),
        });
        let mut next_state = state.clone();
        next_state.known = after;
        *state = Self::after_condition(next_state, condition);
    }

    /// <summary>新的 break（按引用记下它那里 flag 的值）。</summary>
    fn exit(&mut self, evidence: EvidenceSet, value: bool) -> StructuredStatement {
        let id = self.next_marker;
        self.next_marker += 1;
        self.exits.insert(id, value);
        if self.first.is_none() {
            self.first = Some(id);
        }
        StructuredStatement::Break {
            evidence: marker_evidence(&evidence, id),
        }
    }

    /// <summary>条件求过值之后：里面有调用等副作用，要访存的 same 就不再可信。</summary>
    fn after_condition(state: State, condition: &Arc<SemanticExpression>) -> State {
        State {
            fresh: false,
            same: match &state.same {
                Some(same)
                    if !Self::register_only(same) && Self::has_side_effects_expr(condition) =>
                {
                    None
                }
                other => other.clone(),
            },
            ..state
        }
    }

    /// <summary>
    /// 条件求值：读 flag 的地方换成赋给它的值（flag 要删）。值只读寄存器、此刻仍有效时随处可换；要访存的只能换在
    /// 紧挨赋值的那一读（求值挪过去）。条件不读 flag 而赋值还没理由删时，看条件第一个求值的是不是同一次比较的复制。
    /// </summary>
    fn read(
        &mut self,
        condition: &Arc<SemanticExpression>,
        state: &mut State,
    ) -> Arc<SemanticExpression> {
        if self.mentions_expr(condition) {
            let Some(same) = state.same.clone() else {
                self.fail();
                return condition.clone();
            };
            if !Self::register_only(&same)
                && (!state.fresh
                    || !Self::can_substitute_before_effects(condition, self.flag))
            {
                self.fail();
                return condition.clone();
            }
            self.handled += CoreWalk::all(Some(condition))
                .iter()
                .filter(|item| local_id(item) == Some(self.flag))
                .count() as i32;
            let flag = self.flag;
            let substituted =
                CoreExprMap::map(condition.clone(), &|item: Arc<SemanticExpression>| {
                    if local_id(&item) == Some(flag) {
                        same.clone()
                    } else {
                        item
                    }
                });
            let keep_same = Self::register_only(&same);
            state.pending = false;
            state.fresh = false;
            state.same = if keep_same { Some(same) } else { None };
            return substituted;
        }
        if state.pending {
            let Some(same) = state.same.clone() else {
                self.fail();
                return condition.clone();
            };
            if !state.fresh || !Self::duplicates_first_operand(condition, &same) {
                self.fail();
                return condition.clone();
            }
            state.pending = false;
        }
        state.fresh = false;
        condition.clone()
    }

    fn can_substitute_before_effects(
        condition: &Arc<SemanticExpression>,
        flag: i32,
    ) -> bool {
        let mut occurrences = 0usize;
        let mut blocked = false;
        let mut hit_effect_before_flag = false;
        fn walk(
            node: &SemanticExpression,
            flag: i32,
            in_unconditional_prefix: bool,
            occurrences: &mut usize,
            blocked: &mut bool,
            hit_effect_before_flag: &mut bool,
        ) {
            if *blocked || *hit_effect_before_flag {
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && *id == flag
            {
                if !in_unconditional_prefix {
                    *blocked = true;
                    return;
                }
                *occurrences += 1;
                if *occurrences > 1 {
                    *blocked = true;
                }
                return;
            }
            match &node.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "&&" | "||" | "??") => {
                    walk(
                        left,
                        flag,
                        in_unconditional_prefix,
                        occurrences,
                        blocked,
                        hit_effect_before_flag,
                    );
                    walk(
                        right,
                        flag,
                        false,
                        occurrences,
                        blocked,
                        hit_effect_before_flag,
                    );
                    return;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ssa.select" | "select" | "cselect")
                    && !arguments.is_empty() =>
                {
                    walk(
                        &arguments[0],
                        flag,
                        in_unconditional_prefix,
                        occurrences,
                        blocked,
                        hit_effect_before_flag,
                    );
                    for argument in arguments.iter().skip(1) {
                        walk(
                            argument,
                            flag,
                            false,
                            occurrences,
                            blocked,
                            hit_effect_before_flag,
                        );
                    }
                    return;
                }
                _ => {}
            }
            for child in CoreWalk::children(node) {
                walk(
                    &child,
                    flag,
                    in_unconditional_prefix,
                    occurrences,
                    blocked,
                    hit_effect_before_flag,
                );
            }
            if *occurrences == 0 && Splitter::is_effect(node) {
                *hit_effect_before_flag = true;
            }
        }
        walk(
            condition,
            flag,
            true,
            &mut occurrences,
            &mut blocked,
            &mut hit_effect_before_flag,
        );
        occurrences == 1 && !blocked && !hit_effect_before_flag
    }

    fn opaque(
        &mut self,
        statement: &StructuredStatement,
        state: &mut State,
        output: &mut Vec<StructuredStatement>,
    ) {
        if state.pending {
            self.fail();
            return;
        }
        output.push(statement.clone());
        let mut same = state.same.clone();
        if let Some(same_expr) = &same {
            let invalidated = CoreWalk::all(Some(same_expr))
                .iter()
                .filter_map(|local| local_id(local))
                .any(|id| Self::writes(statement, id))
                || (!Self::register_only(same_expr) && Self::has_side_effects_statement(statement));
            if invalidated {
                same = None;
            }
        }
        state.same = same;
        state.fresh = false;
    }

    fn merge(left: &State, right: &State) -> State {
        State {
            known: if left.known == right.known {
                left.known
            } else {
                None
            },
            same: match (&left.same, &right.same) {
                (Some(a), Some(b)) if Arc::ptr_eq(a, b) => Some(a.clone()),
                _ => None,
            },
            fresh: false,
            pending: left.pending || right.pending,
        }
    }

    /// <summary>
    /// <paramref name="condition"/> 取 <paramref name="holds"/> 时 flag 的值：测的是 flag 本身，或是赋给它的
    /// <paramref name="same"/>（或其反面）；<c>&amp;&amp;</c> 成立 / <c>||</c> 不成立时两项都知道，任一项定得下即可；
    /// 反过来只知道至少一项，两种情形要定出同一个值。定不下返回 null。
    /// </summary>
    fn decide(
        &self,
        condition: &Arc<SemanticExpression>,
        holds: bool,
        same: Option<&Arc<SemanticExpression>>,
    ) -> Option<bool> {
        match &condition.kind {
            SemanticExpressionKind::Local { .. } if local_id(condition) == Some(self.flag) => {
                return Some(holds);
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                return self.decide(operand, !holds, same);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                // 右项在左项之后求值：左项有副作用、same 又要访存时，右项那一刻 same 已不可信。
                let right_same: Option<&Arc<SemanticExpression>> =
                    if Self::has_side_effects_expr(left)
                        && same.is_some_and(|same| !Self::register_only(same))
                    {
                        None
                    } else {
                        same
                    };
                if (operator.as_ref() == "&&") == holds {
                    return self
                        .decide(left, holds, same)
                        .or_else(|| self.decide(right, holds, right_same));
                }
                let first = self.decide(left, holds, same);
                let second = self
                    .decide(right, holds, right_same)
                    .or_else(|| self.decide(left, !holds, same));
                return match (first, second) {
                    (Some(a), Some(b)) if a == b => Some(a),
                    _ => None,
                };
            }
            _ => {}
        }
        let same = same?;
        if StructuralEquality::equal_expression(condition, same) {
            return Some(holds);
        }
        let negated = StructuredStatementFactory::negate(condition);
        StructuralEquality::equal_expression(&negated, same).then_some(!holds)
    }

    /// <summary>
    /// 条件第一个求值的操作数就是 <paramref name="same"/>（或其反面），而且里面每处调用 / 访存都出自同一条机器指令：
    /// 这是降层把一次比较复制给了 cset 和分支，删掉赋值那份不少算任何东西。
    /// </summary>
    fn duplicates_first_operand(
        condition: &Arc<SemanticExpression>,
        same: &Arc<SemanticExpression>,
    ) -> bool {
        let mut first: &Arc<SemanticExpression> = condition;
        while let SemanticExpressionKind::Binary { operator, left, .. } = &first.kind
            && matches!(operator.as_ref(), "&&" | "||")
        {
            first = left;
        }
        let candidate: Arc<SemanticExpression> =
            if StructuralEquality::equal_expression(first, same) {
                first.clone()
            } else {
                let negated = StructuredStatementFactory::negate(first);
                if StructuralEquality::equal_expression(&negated, same) {
                    negated
                } else {
                    return false;
                }
            };
        let left = CoreWalk::all(Some(&candidate));
        let right = CoreWalk::all(Some(same));
        left.len() == right.len()
            && left.iter().zip(right.iter()).all(|(a, b)| {
                Self::register_only_node(a)
                    || (std::mem::discriminant(&a.kind) == std::mem::discriminant(&b.kind)
                        && Self::site_of(a).is_some()
                        && Self::site_of(a) == Self::site_of(b))
            })
    }

    fn site_of(expression: &SemanticExpression) -> Option<String> {
        let mut sites: Vec<u64> = expression
            .evidence
            .items()
            .iter()
            .filter(|item| {
                item.source_kind == EvidenceSourceKind::Instruction && item.address_start.is_some()
            })
            .map(|item| item.address_start.unwrap())
            .collect();
        sites.sort_unstable();
        sites.dedup();
        if sites.is_empty() {
            None
        } else {
            Some(
                sites
                    .iter()
                    .map(|site| site.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
        }
    }

    fn mentions_expr(&self, expression: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(expression))
            .iter()
            .any(|item| local_id(item) == Some(self.flag))
    }

    fn mentions_statement(&self, statement: &StructuredStatement) -> bool {
        StructuredExpressionWalk::all(statement)
            .iter()
            .any(|item| local_id(item) == Some(self.flag))
    }

    fn fail(&mut self) -> bool {
        self.failed = true;
        false
    }

    fn register_only(expression: &SemanticExpression) -> bool {
        CoreWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .all(|node| Self::register_only_node(node))
    }

    fn register_only_node(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::Binary { operator, .. }
                if !matches!(
                    operator.as_ref(),
                    "/" | "%"
                        | "/u"
                        | "%u"
                        | "sdiv"
                        | "udiv"
                        | "srem"
                        | "urem"
                        | "div.un"
                        | "rem.un"
                )
        ) || matches!(
            &expression.kind,
            SemanticExpressionKind::Unary { operator, .. }
                if !matches!(
                    operator.as_ref(),
                    "&" | "ref"
                        | "out"
                        | "*"
                        | "deref"
                        | "cast"
                        | "unbox"
                        | "unbox_any"
                        | "checked_cast"
                        | "box"
                        | "++"
                        | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) && !operator.to_ascii_lowercase().contains("addr")
        )
    }

    fn has_side_effects_expr(expression: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(expression))
            .iter()
            .any(|node| Self::is_effect(node))
    }

    fn has_side_effects_statement(statement: &StructuredStatement) -> bool {
        StructuredExpressionWalk::all(statement)
            .iter()
            .any(|node| Self::is_effect(node))
            || Self::statements_of(statement)
                .iter()
                .any(|item| match &item.kind {
                    SemanticStatementKind::Assign { target, .. } => {
                        !matches!(target.kind, SemanticExpressionKind::Local { .. })
                    }
                    SemanticStatementKind::StoreIntrinsic { .. }
                    | SemanticStatementKind::Throw { .. }
                    | SemanticStatementKind::MemoryFence { .. } => true,
                    _ => false,
                })
    }

    fn is_effect(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. }
            | SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::AddressOf { .. }
            | SemanticExpressionKind::StackAlloc { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => matches!(
                operator.as_ref(),
                "/" | "%"
                    | "/u"
                    | "%u"
                    | "sdiv"
                    | "udiv"
                    | "srem"
                    | "urem"
                    | "div.un"
                    | "rem.un"
            ),
            SemanticExpressionKind::Field {
                is_static,
                receiver,
                ..
            } => {
                *is_static
                    || !matches!(
                        receiver.as_ref().map(|receiver| &receiver.kind),
                        Some(SemanticExpressionKind::Parameter { index, .. }) if *index < 0
                    )
            }
            SemanticExpressionKind::Unary { operator, .. } => {
                matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "unbox_any"
                        | "checked_cast"
                        | "*"
                        | "deref"
                        | "box"
                        | "++"
                        | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "&"
                        | "ref"
                        | "out"
                        | "byref"
                ) || operator.to_ascii_lowercase().contains("addr")
            }
            _ => false,
        }
    }

    fn has_jumps(statement: &StructuredStatement) -> bool {
        StructuredLabels::contains_jump_or_label(statement) || Self::contains_try_or_using(statement)
    }

    fn contains_try_or_using(statement: &StructuredStatement) -> bool {
        if matches!(
            statement,
            StructuredStatement::Try { .. } | StructuredStatement::Using { .. }
        ) {
            return true;
        }
        Self::children(statement)
            .iter()
            .any(Self::contains_try_or_using)
    }

    /// <summary>语句（含嵌套）会不会改写局部 <paramref name="id"/>。</summary>
    fn writes(statement: &StructuredStatement, id: i32) -> bool {
        StructuredLocalWrites::writes(statement, id)
    }

    fn statements_of(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => vec![statement.clone()],
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                let mut output = vec![initializer.clone(), iterator.clone()];
                output.extend(Self::statements_of(body));
                output
            }
            StructuredStatement::ForEach { body, .. } => Self::statements_of(body),
            _ => Self::children(statement)
                .iter()
                .flat_map(Self::statements_of)
                .collect(),
        }
    }

    fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut output = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    output.push((**otherwise).clone());
                }
                output
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut output: Vec<StructuredStatement> = cases
                    .iter()
                    .filter_map(|item| match item {
                        StructuredStatement::SwitchCase { body, .. } => Some((**body).clone()),
                        _ => None,
                    })
                    .collect();
                output.push((**default).clone());
                output
            }
            _ => Vec::new(),
        }
    }
}
