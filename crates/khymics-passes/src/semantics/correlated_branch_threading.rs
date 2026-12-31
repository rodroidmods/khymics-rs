//! Port of `Khymics.Decompiler/Semantics/CorrelatedBranchThreading.cs`.
//!
//! 相关分支穿线（jump threading）：块 K 以「局部 L 与常量比较 / 判空」结尾，汇入 K 的各条路上 L 由不同的赋值决定，
//! 其中一些赋值已经定下了这次比较（常量、null、不可能为 null 的值——刚捕到的异常对象、new 出来的对象、this）。
//! 把「这些赋值之后、到 K 为止、不再写 L」的那段区域按结果各复制一份，入边改指副本，副本里的 K 直接跳到定下的那臂。
//!
//! il2cpp 的 finally 正是这样：正常路 `__last_unhandled_exception = 0`、落地点 `= e.ex`，两路汇进共用的 F
//! 和 `if (ex) 再抛`；2021+ 的 FinallyHelper 把 `m_Exception` 放在帧上，恢复成局部后也是这一形；
//! leave 目标的 `switch` 同理。按值分路之后各路的出口才看得清，try / finally 才拆得开。
//! 判据只用数据流与 Itanium C++ ABI（begin_catch 拿到的 wrapper 里装的是被抛出的托管异常，不会是 null）。
//! 只拆「异常路与正常路被 C++ 代码生成汇到一起」的那种汇合：入口里既要有只经异常边可达的块、也要有正常路上的块，
//! 而且每个入口的值都定得下来。普通的 bool 旗标汇合不动——那是源码自己的写法，拆开只会把后面的代码抄几份。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::loop_counter_sinking::try_int64;
use super::straight_line_merge::{keep_reachable, statement_successors};

#[derive(Clone, Debug)]
pub struct CorrelatedBranchThreadingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

const MAXIMUM_REGION_BLOCKS: usize = 24;
const MAXIMUM_REGION_STATEMENTS: usize = 96;
const MAXIMUM_ROUNDS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Unknown,
    True,
    False,
}

/// 一颗局部的值能定到什么程度：常量、或不可能为 null。
#[derive(Clone, Copy, Debug)]
struct Value {
    constant: Option<i64>,
    non_null: bool,
}

impl Value {
    const UNKNOWN: Value = Value {
        constant: None,
        non_null: false,
    };
}

/// 一个入口：`from` 块里最后一次给 L 赋值，然后沿语句后继进入区域的 `into`。
#[derive(Clone, Copy, Debug)]
struct Entry {
    from: i32,
    into: i32,
    outcome: Outcome,
    written: Option<i64>,
}

pub struct CorrelatedBranchThreading;

impl CorrelatedBranchThreading {
    pub fn apply(mut method: SemanticMethod) -> CorrelatedBranchThreadingResult {
        let mut folded: i32 = 0;
        let mut failed: HashSet<i32> = HashSet::new();
        for _ in 0..MAXIMUM_ROUNDS {
            match Self::thread_once(&method, &mut failed) {
                Some(next) => {
                    method = next;
                    folded += 1;
                }
                None => break,
            }
        }
        CorrelatedBranchThreadingResult { method, folded }
    }

    fn thread_once(method: &SemanticMethod, failed: &mut HashSet<i32>) -> Option<SemanticMethod> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        if method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        }) {
            return None;
        }

        let predecessors = Self::statement_predecessors(method);
        let normal = statement_reachable(method);
        let mut landing_pads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            landing_pads.extend(block.exception_successors.iter().copied());
        }
        let definitions = collect_definitions(method);
        for block in &method.blocks {
            if failed.contains(&block.id) {
                continue;
            }
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch { condition, .. } = &last.kind else {
                continue;
            };
            let Some((local_id, decide)) = Self::try_test(condition) else {
                continue;
            };
            if Self::assigns_local(block, local_id) {
                continue;
            }

            if let Some(result) = Self::try_thread(
                method,
                &blocks,
                &predecessors,
                &landing_pads,
                &definitions,
                &normal,
                block,
                last,
                local_id,
                &decide,
            ) {
                return Some(result);
            }
            failed.insert(block.id);
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_thread(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        landing_pads: &HashSet<i32>,
        definitions: &HashMap<i32, SemanticExpression>,
        normal: &HashSet<i32>,
        test: &SemanticBlock,
        branch: &SemanticStatement,
        local_id: i32,
        decide: &dyn Fn(Value) -> Outcome,
    ) -> Option<SemanticMethod> {
        let (branch_true, branch_false) = match &branch.kind {
            SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } => (*true_block, *false_block),
            _ => return None,
        };

        // 从 K 往回收区域：区域里的块都不写 L；写 L 的前驱是入口，按它最后一次赋的值定结果。
        let mut region: HashSet<i32> = HashSet::from([test.id]);
        let mut watched: HashMap<i32, i32> = HashMap::from([(test.id, local_id)]);
        let mut entries: Vec<Entry> = Vec::new();
        let mut unknown_entry = false;
        let mut pending: Vec<i32> = vec![test.id];
        while let Some(current) = pending.pop() {
            if current == method.entry_block_id || landing_pads.contains(&current) {
                // 方法入口 / 落地点进来的 L 不知道是什么。
                unknown_entry = true;
            }

            let tracked = watched[&current];
            let Some(preds) = predecessors.get(&current) else {
                continue;
            };
            for &predecessor in preds.iter() {
                if region.contains(&predecessor) {
                    if Self::last_assignment(&blocks[&predecessor], tracked).is_none()
                        && watched[&predecessor] != tracked
                    {
                        return None;
                    }
                    continue;
                }

                let Some(from) = blocks.get(&predecessor) else {
                    unknown_entry = true;
                    continue;
                };

                let mut reads = tracked;
                if let Some(assigned) = Self::last_assignment(from, tracked) {
                    let copied_local = match &assigned.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    };
                    if copied_local.is_none()
                        || definitions.contains_key(&copied_local.unwrap())
                        || Self::assigns_local(from, copied_local.unwrap())
                    {
                        let written = Self::value_of(&assigned, definitions, 0);
                        entries.push(Entry {
                            from: predecessor,
                            into: current,
                            outcome: decide(written),
                            written: written.constant,
                        });
                        continue;
                    }
                    reads = copied_local.unwrap();
                } else if Self::writes_through_reference(from, tracked) {
                    unknown_entry = true;
                    continue;
                }

                region.insert(predecessor);
                watched.insert(predecessor, reads);
                if region.len() > MAXIMUM_REGION_BLOCKS {
                    return None;
                }
                pending.push(predecessor);
            }
        }

        if unknown_entry
            || entries.is_empty()
            || entries
                .iter()
                .any(|entry| entry.outcome == Outcome::Unknown)
        {
            return None;
        }

        // 各入口定下的结果都一样：就地折成直跳，不用复制。结果不一样才要按值分路复制区域，
        // 那只给「异常路与正常路的汇合」做。
        let mut distinct_outcomes: Vec<Outcome> =
            entries.iter().map(|entry| entry.outcome).collect();
        distinct_outcomes.dedup();
        let mixed = distinct_outcomes.len() > 1;
        if mixed
            && (!entries.iter().any(|entry| !normal.contains(&entry.from))
                || !entries.iter().any(|entry| normal.contains(&entry.from)))
            && !(entries.iter().all(|entry| entry.written.is_some())
                && entries
                    .iter()
                    .any(|entry| entry.written != Some(0) && entry.written != Some(1)))
        {
            return None;
        }

        if region
            .iter()
            .map(|id| blocks[id].statements.len())
            .sum::<usize>()
            > MAXIMUM_REGION_STATEMENTS
            || !Self::is_acyclic(&region, blocks)
            || region.contains(&branch_true)
            || region.contains(&branch_false)
        {
            return None;
        }

        // 按 Outcome 分组，组大小降序（C# 的 GroupBy(...).OrderByDescending(Count)）。
        let mut groups: Vec<(Outcome, Vec<Entry>)> = Vec::new();
        for entry in &entries {
            if entry.outcome == Outcome::Unknown {
                continue;
            }
            match groups
                .iter_mut()
                .find(|(outcome, _)| *outcome == entry.outcome)
            {
                Some((_, members)) => members.push(*entry),
                None => groups.push((entry.outcome, vec![*entry])),
            }
        }
        groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

        let any_unknown = entries
            .iter()
            .any(|entry| entry.outcome == Outcome::Unknown);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();
        let mut next_id: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        for (group_index, (outcome, members)) in groups.iter().enumerate() {
            let target = if *outcome == Outcome::True {
                branch_true
            } else {
                branch_false
            };
            if !any_unknown && group_index == 0 {
                // 没有不明入口时，最多的那一类直接用原区域：K 改成直跳。
                rewritten.insert(
                    test.id,
                    Self::replace(
                        test,
                        SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: target,
                            },
                            evidence: branch.evidence.clone(),
                        },
                    ),
                );
                continue;
            }

            let mut ordered_region: Vec<i32> = region.iter().copied().collect();
            ordered_region.sort_unstable();
            let mut map: HashMap<i32, i32> = HashMap::new();
            for id in &ordered_region {
                map.insert(*id, next_id);
                next_id += 1;
            }
            for &id in &ordered_region {
                let original = &blocks[&id];
                let mut statements: Vec<SemanticStatement> = original
                    .statements
                    .iter()
                    .map(|stmt| Self::remap(stmt, &map))
                    .collect();
                if id == test.id {
                    let last_index = statements.len() - 1;
                    statements[last_index] = SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: target,
                        },
                        evidence: branch.evidence.clone(),
                    };
                }
                added.push(SemanticBlock {
                    id: map[&id],
                    statements: Arc::from(statements),
                    exception_successors: original.exception_successors.clone(),
                });
            }

            for entry in members {
                let from = rewritten
                    .get(&entry.from)
                    .cloned()
                    .unwrap_or_else(|| blocks[&entry.from].clone());
                rewritten.insert(
                    entry.from,
                    Self::redirect(&from, entry.into, map[&entry.into]),
                );
            }
        }

        if added.is_empty() && rewritten.is_empty() {
            return None;
        }

        let mut result = method.clone();
        let mut new_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        new_blocks.extend(added);
        result.blocks = new_blocks;
        Some(keep_reachable(&result, &HashMap::new()))
    }

    /// 分支条件是「局部与常量比较」：`L == c`、`L != c`，L 外面可以套截断 / 扩展 / 转换，
    /// 也可以先 `& 1`（bool 在 w 寄存器里只看最低位）。返回按 L 的值判定结果的函数。
    fn try_test(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(i32, Box<dyn Fn(Value) -> Outcome>)> {
        let mut negate = false;
        let mut current: Arc<SemanticExpression> = condition.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "!" {
                break;
            }
            negate = !negate;
            current = operand.clone();
        }

        // 裸的真值测试 `if (L)` / `if (!L)` 就是 `L != 0`。
        let mut truth: Arc<SemanticExpression> = current.clone();
        loop {
            match &truth.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate"
                            | "zero_extend"
                            | "sign_extend"
                            | "cast"
                            | "int_convert"
                            | "uint_convert"
                    ) =>
                {
                    truth = operand.clone();
                }
                _ => break,
            }
        }
        if matches!(truth.kind, SemanticExpressionKind::Local { .. }) {
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: current.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unknown,
                            evidence: current.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: current.evidence.clone(),
                    }),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: current.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: current.evidence.clone(),
            });
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }

        let (mut side, constant) = if let Some(value) = try_int64(right) {
            (left.clone(), value)
        } else if let Some(value) = try_int64(left) {
            (right.clone(), value)
        } else {
            return None;
        };

        let mut mask: Option<i64> = None;
        loop {
            match &side.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate"
                            | "zero_extend"
                            | "sign_extend"
                            | "cast"
                            | "int_convert"
                            | "uint_convert"
                    ) =>
                {
                    side = operand.clone();
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left: masked_left,
                    right: masked_right,
                } if operator.as_ref() == "&" && mask.is_none() => match try_int64(masked_right) {
                    Some(bits) => {
                        mask = Some(bits);
                        side = masked_left.clone();
                    }
                    None => break,
                },
                _ => break,
            }
        }

        let SemanticExpressionKind::Local { id: local_id, .. } = &side.kind else {
            return None;
        };
        let local_id = *local_id;
        let equal = operator.as_ref() == "==";
        Some((
            local_id,
            Box::new(move |value: Value| {
                let holds: Option<bool> = if let Some(known) = value.constant {
                    Some(
                        (match mask {
                            Some(m) => known & m,
                            None => known,
                        }) == constant,
                    )
                } else if value.non_null && mask.is_none() && constant == 0 {
                    Some(false)
                } else {
                    None
                };
                let Some(result) = holds else {
                    return Outcome::Unknown;
                };
                let taken = if equal { result } else { !result };
                if taken ^ negate {
                    Outcome::True
                } else {
                    Outcome::False
                }
            }),
        ))
    }

    /// 赋给 L 的值能定到什么程度：常量、或不可能为 null。
    fn value_of(
        value: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        depth: i32,
    ) -> Value {
        if let Some(constant) = try_int64(value) {
            return Value {
                constant: Some(constant),
                non_null: constant != 0,
            };
        }

        match &value.kind {
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::NewArray { .. } => {
                Value {
                    constant: None,
                    non_null: true,
                }
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            } => Value {
                constant: None,
                non_null: true,
            },
            SemanticExpressionKind::Parameter { index: -1, .. } => Value {
                constant: None,
                non_null: true,
            },
            // NOTE(port): C# 问 `StructuredCxxPersonality.IsCaughtException`
            // （Structuring 波次），名字就是 `caught.exception` 内建，等价内联。
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "caught.exception" =>
            {
                Value {
                    constant: None,
                    non_null: true,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" => {
                // Itanium ABI：begin_catch 返回异常对象（Il2CppExceptionWrapper），偏移 0 是被抛出的托管异常。
                let offsets_ok = arguments.len() == 1
                    || arguments.len() == 2 && try_int64(&arguments[1]) == Some(0);
                if offsets_ok {
                    if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                        if let Some(caught) = definitions.get(id) {
                            if is_begin_catch(caught) {
                                return Value {
                                    constant: None,
                                    non_null: true,
                                };
                            }
                        }
                    }
                }
                Value::UNKNOWN
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "zero_extend" | "sign_extend" | "truncate"
                ) =>
            {
                if depth < 4 {
                    Self::value_of(operand, definitions, depth + 1)
                } else {
                    Value::UNKNOWN
                }
            }
            SemanticExpressionKind::Local { id, .. } if depth < 4 => match definitions.get(id) {
                Some(definition) => Self::value_of(definition, definitions, depth + 1),
                None => Value::UNKNOWN,
            },
            _ => Value::UNKNOWN,
        }
    }

    fn last_assignment(block: &SemanticBlock, local_id: i32) -> Option<SemanticExpression> {
        for statement in block.statements.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    return Some((**value).clone());
                }
            }
        }
        None
    }

    fn assigns_local(block: &SemanticBlock, local_id: i32) -> bool {
        Self::last_assignment(block, local_id).is_some()
            || Self::writes_through_reference(block, local_id)
    }

    /// L 作 ref / out 实参交给调用：被调方可以改它。
    fn writes_through_reference(block: &SemanticBlock, local_id: i32) -> bool {
        block.statements.iter().any(|statement| {
            SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                let SemanticExpressionKind::Call { parameter_types, arguments, .. } = &node.kind else {
                    return false;
                };
                arguments.iter().enumerate().any(|(index, argument)| {
                    matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                        && parameter_types
                            .get(index)
                            .is_some_and(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
                })
            })
        })
    }

    fn is_acyclic(region: &HashSet<i32>, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        fn visit(
            id: i32,
            region: &HashSet<i32>,
            blocks: &HashMap<i32, SemanticBlock>,
            state: &mut HashMap<i32, i32>,
        ) -> bool {
            match state.get(&id).copied().unwrap_or(0) {
                1 => return false,
                2 => return true,
                _ => {}
            }
            state.insert(id, 1);
            for successor in statement_successors(&blocks[&id]) {
                if region.contains(&successor) && !visit(successor, region, blocks, state) {
                    return false;
                }
            }
            state.insert(id, 2);
            true
        }

        let mut state: HashMap<i32, i32> = HashMap::new();
        region
            .iter()
            .all(|&start| visit(start, region, blocks, &mut state))
    }

    fn statement_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in statement_successors(block) {
                if seen.insert(successor) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
        }
        predecessors
    }

    fn replace(block: &SemanticBlock, terminator: SemanticStatement) -> SemanticBlock {
        let mut statements = block.statements.to_vec();
        let last = statements.len() - 1;
        statements[last] = terminator;
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    fn redirect(block: &SemanticBlock, from: i32, to: i32) -> SemanticBlock {
        // Empty blocks carry no terminator to redirect; leave them untouched
        // instead of panicking on `.last().expect("terminator")`.
        let Some(last) = block.statements.last().cloned() else {
            return block.clone();
        };
        let terminator = match &last.kind {
            SemanticStatementKind::Branch { target_block } if *target_block == from => {
                SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block: to },
                    evidence: last.evidence.clone(),
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: if *true_block == from { to } else { *true_block },
                    false_block: if *false_block == from {
                        to
                    } else {
                        *false_block
                    },
                },
                evidence: last.evidence.clone(),
            },
            _ => last.clone(),
        };
        Self::replace(block, terminator)
    }

    fn remap(statement: &SemanticStatement, map: &HashMap<i32, i32>) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Branch { target_block } => SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: map.get(target_block).copied().unwrap_or(*target_block),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: map.get(true_block).copied().unwrap_or(*true_block),
                    false_block: map.get(false_block).copied().unwrap_or(*false_block),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }
}

/// NOTE(port): `StructuredCxxPersonality.IsCxa(expr, "begin_catch")`（Structuring 波次）
/// 的内联等价：名字等价于 `__cxa_begin_catch` / `call.__cxa_begin_catch` / 以 `.` 结尾同后缀。
fn is_begin_catch(expression: &SemanticExpression) -> bool {
    let name: &str = match &expression.kind {
        SemanticExpressionKind::Call { display_name, .. } => display_name.as_ref(),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
        _ => return false,
    };
    name == "__cxa_begin_catch"
        || name == "call.__cxa_begin_catch"
        || name.ends_with(".__cxa_begin_catch")
}

/// `StructuredCxxPersonality.IsCxa(expr, leaf)` 的同名内联版（finally_handler_folding 共用）。
pub(crate) fn is_cxa(expression: &SemanticExpression, leaf: &str) -> bool {
    let name: &str = match &expression.kind {
        SemanticExpressionKind::Call { display_name, .. } => display_name.as_ref(),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
        _ => return false,
    };
    let suffix = format!("__cxa_{leaf}");
    name == suffix || name == format!("call.{suffix}") || name.ends_with(&format!(".{suffix}"))
}

/// `SemanticReachability.StatementReachable` 的内联版（只沿语句后继，不含异常边、不含跳转表边）。
fn statement_reachable(method: &SemanticMethod) -> HashSet<i32> {
    let blocks: HashMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let mut reachable: HashSet<i32> = HashSet::new();
    let mut pending = vec![method.entry_block_id];
    while let Some(current) = pending.pop() {
        if !reachable.insert(current) {
            continue;
        }
        if let Some(block) = blocks.get(&current) {
            pending.extend(statement_successors(block));
        }
    }
    reachable
}

/// 转发到已移植的 `SemanticDefinitions.Collect`（签名一致到值类型为止：
/// 本文件的调用方要 `SemanticExpression` 值，这里把 `Arc` 解包克隆）。
pub(crate) fn collect_definitions(method: &SemanticMethod) -> HashMap<i32, SemanticExpression> {
    super::semantic_definitions::SemanticDefinitions::collect(method)
        .into_iter()
        .map(|(id, value)| (id, (*value).clone()))
        .collect()
}

/// 转发到已移植的 `SemanticDefinitions.ByRefArguments(method, None)`。
pub(crate) fn by_ref_arguments(method: &SemanticMethod) -> HashSet<i32> {
    super::semantic_definitions::SemanticDefinitions::by_ref_arguments(method, None)
        .into_iter()
        .collect()
}
