//! Port of `Khymics.Decompiler/Semantics/EdgeConstantReturnSplitting.cs`.
//!
//! 按入边上已经定下的值，把共用的 return 块拆开。
//!
//! LLVM 把 `for (…) if (p) return false; return true;` 收成一条共用的 `ret`：返回值放进一个寄存器，
//! 各出口在跳过去之前把它定成 0 / 1，而且常和循环条件共用同一次比较（`r = i >= n; if (i < n) continue;`），
//! 循环里还要把上一轮的 r 抄来抄去。结构化之后就是 `num2 = num; … return (int)(num2 & 1L) != 0;`。
//! 源码是各个出口自己 return 常量。
//!
//! 做法：沿 CFG 前向传播局部的 0 / 1 事实（比较的结果、bool 型的值只能是 0 或 1），在条件分支的两条出边上按条件细化：
//! `if (r)` 两臂上 0/1 值的 r 分别是 1 / 0；同块里 `m = a < b` 之后按同一比较或它的否定分支，两臂上 m 分别定成 1 / 0。
//! 只 return 一个局部的纯函数的块，按入边上那个局部的常量各建一份 `return f(c)`，入边改指过去。
//!
//! 返回值常在 return 前面的汇合块里才算出来（`r = 1 ^ m; goto ret`），所以拆的是「纯计算尾链」：只给局部赋
//! 无调用的值、直跳到 return 的那串块，按每条进链的边把链走一遍。
//!
//! 只拆编译器合并出来的返回：那个局部至少有两处赋值（是汇合出来的值），每条进链的边上都定成了常量，
//! 而且是这条路上亲手赋的旗标式的值（尾链里，或边的来处；常量 / 拷贝 / 比较）。
//! 源码自己写的 `bool ok = TryX(); if (ok) Log(); return ok;` 只有一处赋值、赋的是调用结果，原样保留。
//!
//! 判据只用数据流与整数比较的代数性质：有序比较取否定只对整数成立（浮点有 NaN）；只追踪 0 和 1 两个值，
//! 它们在任何位宽、任何符号性下都是同一个数，不用猜寄存器宽度。不绑方法、类型或 Unity 版本。
//!
//! NOTE(port): `SemanticSubstitution.CountUses`（Wave 0 foundation）未移植，
//! 按其定义（赋值目标不算使用）在本文件内联。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use super::correlated_branch_threading::by_ref_arguments;
use super::loop_counter_sinking::const_int64;
use super::straight_line_merge::{keep_reachable, with_blocks};

#[derive(Clone, Debug)]
pub struct EdgeConstantReturnSplittingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

const MAXIMUM_SELECTOR: i64 = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FactKind {
    /// 值就是 `Fact.value`（0 或 1）。
    Constant,
    /// 值是 0 或 1，哪一个不知道。
    Boolean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Fact {
    kind: FactKind,
    value: i64,
}

impl Fact {
    fn of(value: i64) -> Self {
        Fact {
            kind: FactKind::Constant,
            value,
        }
    }
    const BOOLEAN: Fact = Fact {
        kind: FactKind::Boolean,
        value: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EdgeArm {
    Jump,
    True,
    False,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Edge {
    from: i32,
    arm: EdgeArm,
}

type Facts = HashMap<i32, Fact>;

pub struct EdgeConstantReturnSplitting;

impl EdgeConstantReturnSplitting {
    pub fn apply(method: SemanticMethod) -> EdgeConstantReturnSplittingResult {
        let mut assignments: HashMap<i32, i32> = HashMap::new();
        let mut uses: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    *assignments.entry(*id).or_insert(0) += 1;
                }
            }
            count_uses_statement(statement, &mut uses);
        }

        let selectors = Self::selector_locals(&method);
        let mut candidates: HashMap<i32, (SemanticStatement, SemanticExpression)> = HashMap::new();
        let mut selected: HashMap<i32, SemanticStatement> = HashMap::new();
        for block in &method.blocks {
            if block.statements.is_empty()
                || !block.exception_successors.is_empty()
                || block.id == method.entry_block_id
            {
                continue;
            }
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::Return { value: Some(value) } = &last.kind else {
                continue;
            };
            let Some(inlined) = Self::inline_temporaries(block, value, &assignments, &uses) else {
                continue;
            };
            if let Some(local) = Self::returned_local(&inlined) {
                let mut returned = last.clone();
                if let SemanticStatementKind::Return { value } = &mut returned.kind {
                    *value = Some(inlined.clone());
                }
                candidates.insert(block.id, (returned, (*local).clone()));
            } else if Self::reads_selector(&inlined, &selectors) {
                let mut returned = last.clone();
                if let SemanticStatementKind::Return { value } = &mut returned.kind {
                    *value = Some(inlined.clone());
                }
                selected.insert(block.id, returned);
            }
        }

        // 跳转只许出现在块尾：数据流按「块尾一个终结符」逐边传播。
        let mid_block_jump = method.blocks.iter().any(|block| {
            block.statements[..block.statements.len().saturating_sub(1)]
                .iter()
                .any(|statement| {
                    matches!(
                        statement.kind,
                        SemanticStatementKind::Branch { .. }
                            | SemanticStatementKind::ConditionalBranch { .. }
                            | SemanticStatementKind::IndirectBranch { .. }
                    )
                })
        });
        let has_indirect = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        });
        if (candidates.is_empty() && selected.is_empty()) || mid_block_jump || has_indirect {
            return EdgeConstantReturnSplittingResult { method, folded: 0 };
        }

        let edges = Self::analyse(&method, &selectors);

        let mut landing_pads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            landing_pads.extend(block.exception_successors.iter().copied());
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();
        let mut next_id: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        let mut folded: i32 = 0;

        for (&return_block, (returned, local_expr)) in &candidates {
            let SemanticExpressionKind::Local { id: local_id, .. } = &local_expr.kind else {
                continue;
            };
            let local_id = *local_id;
            if assignments.get(&local_id).copied().unwrap_or(0) < 2 {
                continue;
            }

            // 尾链：只给局部赋无调用的值、再直跳进 R（或尾链里别的块）的块。
            let tail = Self::pure_tail(return_block, &method, &landing_pads);
            let mut groups: std::collections::BTreeMap<i64, Vec<(i32, EdgeArm)>> =
                std::collections::BTreeMap::new();
            let mut complete = true;
            for block in &method.blocks {
                if tail.contains(&block.id) {
                    continue;
                }
                for (arm, target) in Self::arms(block) {
                    if !tail.contains(&target) {
                        continue;
                    }
                    let Some(state) = edges.get(&Edge {
                        from: block.id,
                        arm,
                    }) else {
                        complete = false;
                        continue;
                    };
                    let Some(walked) = Self::walk(
                        target,
                        return_block,
                        &blocks,
                        state.clone(),
                        local_id,
                        &selectors,
                    ) else {
                        complete = false;
                        continue;
                    };
                    let Some(fact) = walked.0.get(&local_id) else {
                        complete = false;
                        continue;
                    };
                    if fact.kind != FactKind::Constant
                        || (!walked.1 && !Self::assigns_flag(block, local_id))
                    {
                        complete = false;
                        continue;
                    }
                    groups.entry(fact.value).or_default().push((block.id, arm));
                }
            }

            if !complete || groups.is_empty() {
                continue;
            }

            let Some(return_value) = (match &returned.kind {
                SemanticStatementKind::Return { value } => value.clone(),
                _ => None,
            }) else {
                continue;
            };
            for (value, members) in &groups {
                let new_value = Self::substitute(&return_value, local_id, *value);
                let mut copy_return = returned.clone();
                if let SemanticStatementKind::Return { value } = &mut copy_return.kind {
                    *value = Some(new_value);
                }
                added.push(SemanticBlock {
                    id: next_id,
                    statements: Arc::from(vec![copy_return]),
                    exception_successors: Arc::from(Vec::new()),
                });
                let copy_id = next_id;
                next_id += 1;
                for &(from, arm) in members {
                    let source = rewritten
                        .get(&from)
                        .cloned()
                        .unwrap_or_else(|| blocks[&from].clone());
                    rewritten.insert(from, Self::redirect(&source, arm, copy_id));
                }
                folded += members.len() as i32;
            }
        }

        for (&return_block, returned) in &selected {
            folded += Self::split_selected_return(
                return_block,
                returned,
                &method,
                &blocks,
                &landing_pads,
                &edges,
                &selectors,
                &mut rewritten,
                &mut added,
                &mut next_id,
            );
        }

        if folded == 0 {
            return EdgeConstantReturnSplittingResult { method, folded: 0 };
        }

        let base = with_blocks(&method, {
            let mut all = method.blocks.clone();
            all.extend(added);
            let mut merged: Vec<SemanticBlock> = all
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            // added blocks are already in `all` past the originals; keep_reachable
            // below applies `rewritten` over the base again, so duplicates are avoided
            // by only mapping originals here.
            let originals_len = method.blocks.len();
            let mut result: Vec<SemanticBlock> = merged.drain(..originals_len).collect();
            result.extend(merged);
            result
        });
        EdgeConstantReturnSplittingResult {
            method: keep_reachable(&base, &HashMap::new()),
            folded,
        }
    }

    /// return 值读编译器选择子：进尾链的每条边上整个值都定成常量时各自 return 那个常量。
    #[allow(clippy::too_many_arguments)]
    fn split_selected_return(
        return_block: i32,
        returned: &SemanticStatement,
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        landing_pads: &HashSet<i32>,
        edges: &HashMap<Edge, Facts>,
        selectors: &HashSet<i32>,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        added: &mut Vec<SemanticBlock>,
        next_id: &mut i32,
    ) -> i32 {
        let tail = Self::pure_tail(return_block, method, landing_pads);
        let mut groups: std::collections::BTreeMap<i64, Vec<(i32, EdgeArm)>> =
            std::collections::BTreeMap::new();
        let Some(return_value) = (match &returned.kind {
            SemanticStatementKind::Return { value } => value.clone(),
            _ => None,
        }) else {
            return 0;
        };
        for block in &method.blocks {
            if tail.contains(&block.id) {
                continue;
            }
            for (arm, target) in Self::arms(block) {
                if !tail.contains(&target) {
                    continue;
                }
                let Some(state) = edges.get(&Edge {
                    from: block.id,
                    arm,
                }) else {
                    return 0;
                };
                let Some(walked) =
                    Self::walk(target, return_block, blocks, state.clone(), -1, selectors)
                else {
                    return 0;
                };
                let peeled = Self::peeled(&return_value);
                let Some(fact) = Self::evaluate(&peeled, &walked.0) else {
                    return 0;
                };
                if fact.kind != FactKind::Constant {
                    return 0;
                }
                groups.entry(fact.value).or_default().push((block.id, arm));
            }
        }

        let mut folded: i32 = 0;
        for (value, members) in &groups {
            let peeled = Self::peeled(&return_value);
            let constant = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(*value),
                    written_to_register: false,
                },
                ty: peeled.ty.clone(),
                evidence: peeled.evidence.clone(),
            });
            let peeled_clone = peeled.clone();
            let new_value = SemanticExpressionRewrite::expression(
                return_value.clone(),
                &|node: Arc<SemanticExpression>| {
                    if *node == *peeled_clone {
                        constant.clone()
                    } else {
                        node
                    }
                },
                true,
            );
            let mut copy_return = returned.clone();
            if let SemanticStatementKind::Return { value: slot } = &mut copy_return.kind {
                *slot = Some(new_value);
            }
            added.push(SemanticBlock {
                id: *next_id,
                statements: Arc::from(vec![copy_return]),
                exception_successors: Arc::from(Vec::new()),
            });
            let copy_id = *next_id;
            *next_id += 1;
            for &(from, arm) in members {
                let source = rewritten
                    .get(&from)
                    .cloned()
                    .unwrap_or_else(|| blocks[&from].clone());
                rewritten.insert(from, Self::redirect(&source, arm, copy_id));
            }
            folded += members.len() as i32;
        }
        folded
    }

    fn peeled(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && !arguments.is_empty() => {
                Arc::new(arguments[0].clone())
            }
            _ => value.clone(),
        }
    }

    fn reads_selector(value: &SemanticExpression, selectors: &HashSet<i32>) -> bool {
        !selectors.is_empty()
            && SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
                .iter()
                .all(|node| {
                    matches!(node.kind,
                        SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Binary { .. })
                        || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "abi.return_cast")
                })
            && SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if selectors.contains(id)))
    }

    /// 编译器选择子：每次赋值都是小的非负整数字面量、至少两种值，每次读都只是和字面量比相等。
    fn selector_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut values: HashMap<i32, HashSet<i64>> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        let mut reads: HashMap<i32, i32> = HashMap::new();
        let mut tested: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let mut read_statements: Vec<SemanticStatement> = vec![statement.clone()];
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    match Self::literal(value) {
                        Some(literal) if (0..=MAXIMUM_SELECTOR).contains(&literal) => {
                            values.entry(*id).or_default().insert(literal);
                        }
                        _ => {
                            rejected.insert(*id);
                        }
                    }
                }
                read_statements = vec![SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: value.clone(),
                    },
                    evidence: statement.evidence.clone(),
                }];
            }

            for node in read_statements
                .iter()
                .flat_map(SemanticExpressionWalk::all_statement)
            {
                match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *reads.entry(*id).or_insert(0) += 1;
                    }
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "==" | "!=") => {
                        if Self::literal(right).is_some() {
                            if let Some(left_local) = Self::converted_local(left) {
                                *tested.entry(left_local).or_insert(0) += 1;
                            }
                        } else if Self::literal(left).is_some() {
                            if let Some(right_local) = Self::converted_local(right) {
                                *tested.entry(right_local).or_insert(0) += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        values
            .iter()
            .filter(|(id, seen)| {
                !rejected.contains(*id)
                    && seen.len() >= 2
                    && seen.iter().any(|value| *value > 1)
                    && reads.get(*id).copied().unwrap_or(0) == tested.get(*id).copied().unwrap_or(0)
            })
            .map(|(id, _)| *id)
            .collect()
    }

    fn converted_local(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "truncate" | "zero_extend" | "int_convert" | "cast"
            ) && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 8) =>
            {
                Self::converted_local(operand)
            }
            _ => None,
        }
    }

    /// 赋值之后这个局部的事实：选择子按字面量记，别的按 0 / 1 求值。
    fn assigned_fact(
        local: i32,
        value: &SemanticExpression,
        state: &Facts,
        selectors: &HashSet<i32>,
    ) -> Option<Fact> {
        if selectors.contains(&local) {
            if let Some(literal) = Self::literal(value) {
                return Some(Fact::of(literal));
            }
        }
        Self::evaluate(value, state)
    }

    /// return 前面同块里只为它算的临时代进 return 值。
    fn inline_temporaries(
        block: &SemanticBlock,
        value: &Arc<SemanticExpression>,
        assignments: &HashMap<i32, i32>,
        uses: &HashMap<i32, i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = value.clone();
        if block.statements.len() < 2 {
            // C# 从 Length-2 起循环；只有 return 时原样返回。
            return Some(current);
        }
        for index in (0..block.statements.len() - 1).rev() {
            let SemanticStatementKind::Assign {
                target,
                value: computed,
            } = &block.statements[index].kind
            else {
                return None;
            };
            let SemanticExpressionKind::Local {
                id: temporary_id, ..
            } = &target.kind
            else {
                return None;
            };
            if !Self::is_flag_value(computed)
                || assignments.get(temporary_id).copied().unwrap_or(0) != 1
                || uses.get(temporary_id).copied().unwrap_or(0) != 1
                || !mentions(&current, *temporary_id)
            {
                return None;
            }
            let computed = computed.clone();
            let temporary_id = *temporary_id;
            current = SemanticExpressionMap::map(current, &|node: Arc<SemanticExpression>| {
                if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == temporary_id)
                {
                    computed.clone()
                } else {
                    node
                }
            });
        }
        Some(current)
    }

    /// return 值里只出现一个局部、其余是常量 / 运算 / ABI 返回转换时，就是那个局部。
    fn returned_local(value: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let mut found: Option<Arc<SemanticExpression>> = None;
        for node in SemanticExpressionWalk::all(Some(&Arc::new(value.clone()))) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(existing) = &found {
                        if let SemanticExpressionKind::Local {
                            id: existing_id, ..
                        } = &existing.kind
                        {
                            if existing_id != id {
                                return None;
                            }
                        }
                    } else {
                        found = Some(node.clone());
                    }
                }
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Unary { .. }
                | SemanticExpressionKind::Binary { .. } => {}
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "abi.return_cast" => {}
                _ => return None,
            }
        }
        found
    }

    /// 从 R 往回收「只给局部赋旗标式的值、再直跳进已收的块」的块。
    fn pure_tail(
        return_block: i32,
        method: &SemanticMethod,
        landing_pads: &HashSet<i32>,
    ) -> HashSet<i32> {
        let mut tail: HashSet<i32> = HashSet::from([return_block]);
        loop {
            let mut changed = false;
            for block in &method.blocks {
                if tail.contains(&block.id)
                    || block.id == method.entry_block_id
                    || landing_pads.contains(&block.id)
                    || !block.exception_successors.is_empty()
                    || block.statements.is_empty()
                {
                    continue;
                }
                let SemanticStatementKind::Branch { target_block: next } =
                    &block.statements.last().expect("non-empty").kind
                else {
                    continue;
                };
                if !tail.contains(next) {
                    continue;
                }
                let prefix_ok = block.statements[..block.statements.len() - 1].iter().all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::is_flag_value(value))
                });
                if prefix_ok {
                    tail.insert(block.id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        tail
    }

    /// 按边上的事实沿尾链走到 R；返回到 R 时的事实，以及路上是否给 local 赋过值。
    fn walk(
        start: i32,
        return_block: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        mut state: Facts,
        local: i32,
        selectors: &HashSet<i32>,
    ) -> Option<(Facts, bool)> {
        let mut assigned = false;
        let mut current = start;
        let mut steps = 0usize;
        while current != return_block {
            if steps > blocks.len() {
                return None;
            }
            steps += 1;
            let block = blocks.get(&current)?;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                            match Self::assigned_fact(*target_id, value, &state, selectors) {
                                Some(fact) => {
                                    state.insert(*target_id, fact);
                                }
                                None => {
                                    state.remove(target_id);
                                }
                            }
                            assigned |= *target_id == local;
                        }
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        current = *target_block;
                    }
                    _ => {}
                }
            }
        }
        Some((state, assigned))
    }

    /// 边的来处最后一次给 local 赋的是旗标式的值。
    fn assigns_flag(block: &SemanticBlock, local: i32) -> bool {
        for statement in block.statements.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    return Self::is_flag_value(value);
                }
            }
        }
        false
    }

    fn is_flag_value(value: &Arc<SemanticExpression>) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. }
        ) || (matches!(
            value.kind,
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
        ) && SemanticExpressionWalk::all(Some(value)).iter().all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Unary { .. }
                    | SemanticExpressionKind::Binary { .. }
            )
        }))
    }

    /// 局部换成常量，能定下来的运算顺手折掉（只折出 0 / 1）。
    fn substitute(
        value: &Arc<SemanticExpression>,
        local_id: i32,
        constant: i64,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
            if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(constant),
                        written_to_register: false,
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
            if matches!(
                node.kind,
                SemanticExpressionKind::Unary { .. } | SemanticExpressionKind::Binary { .. }
            ) {
                if let Some(fact) = Self::evaluate_inner(&node, &Facts::new()) {
                    if fact.kind == FactKind::Constant {
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(fact.value),
                                written_to_register: false,
                            },
                            ty: node.ty.clone(),
                            evidence: node.evidence.clone(),
                        });
                    }
                }
            }
            node
        })
    }

    fn arms(block: &SemanticBlock) -> Vec<(EdgeArm, i32)> {
        match block.statements.last().map(|stmt| &stmt.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => {
                vec![(EdgeArm::Jump, *target_block)]
            }
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) => {
                vec![(EdgeArm::True, *true_block), (EdgeArm::False, *false_block)]
            }
            _ => Vec::new(),
        }
    }

    fn redirect(block: &SemanticBlock, arm: EdgeArm, target: i32) -> SemanticBlock {
        let mut statements = block.statements.to_vec();
        let last_index = statements.len() - 1;
        let next = match (&statements[last_index].kind, arm) {
            (SemanticStatementKind::Branch { .. }, EdgeArm::Jump) => SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: target,
                },
                evidence: statements[last_index].evidence.clone(),
            },
            (
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block: _,
                    false_block,
                },
                EdgeArm::True,
            ) => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: target,
                    false_block: *false_block,
                },
                evidence: statements[last_index].evidence.clone(),
            },
            (
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block: _,
                },
                EdgeArm::False,
            ) => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: *true_block,
                    false_block: target,
                },
                evidence: statements[last_index].evidence.clone(),
            },
            _ => statements[last_index].clone(),
        };
        statements[last_index] = next;
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }

    // ------------------------------------------------------------------ 数据流

    /// 每条出边上的事实。入口块、落地点不继承事实；取过地址的局部可能被调用改写，不追踪。
    fn analyse(method: &SemanticMethod, selectors: &HashSet<i32>) -> HashMap<Edge, Facts> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut landing_pads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            landing_pads.extend(block.exception_successors.iter().copied());
        }
        let mut untracked = Self::address_taken_locals(method);
        // 作 ref / out 实参交给调用的局部：调用之后的值是被调方写的。
        untracked.extend(by_ref_arguments(method));
        let tracked = Self::flag_locals(method);
        untracked.retain(|id| tracked.contains(id));

        let mut incoming: HashMap<i32, Vec<Edge>> = HashMap::new();
        for block in &method.blocks {
            for (arm, target) in Self::arms(block) {
                incoming.entry(target).or_default().push(Edge {
                    from: block.id,
                    arm,
                });
            }
        }

        let mut edges: HashMap<Edge, Facts> = HashMap::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::new();
        // 落地点只经异常边可达：也从这里起步。
        let mut starts: Vec<i32> = landing_pads.iter().copied().collect();
        starts.push(method.entry_block_id);
        for start in starts {
            if queued.insert(start) {
                pending.push_back(start);
            }
        }

        let mut budget: i64 = method.blocks.len() as i64 * 16 + 64;
        while let Some(id) = pending.pop_front() {
            queued.remove(&id);
            budget -= 1;
            if budget < 0 {
                break;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let state: Facts = if id == method.entry_block_id || landing_pads.contains(&id) {
                Facts::new()
            } else if let Some(merged) = Self::entry_state(incoming.get(&id), &edges) {
                merged
            } else {
                continue;
            };

            for (edge, facts) in Self::transfer(block, state, &tracked, &untracked, selectors) {
                if edges
                    .get(&edge)
                    .is_some_and(|previous| same_facts(previous, &facts))
                {
                    continue;
                }
                let target = Self::arms(block)
                    .iter()
                    .find(|(arm, _)| *arm == edge.arm)
                    .map(|(_, target)| *target);
                edges.insert(edge, facts);
                if let Some(target) = target {
                    if queued.insert(target) {
                        pending.push_back(target);
                    }
                }
            }
        }

        // 没收敛（预算用完）就当什么都不知道：宁可不拆。
        if budget < 0 { HashMap::new() } else { edges }
    }

    fn entry_state(incoming: Option<&Vec<Edge>>, edges: &HashMap<Edge, Facts>) -> Option<Facts> {
        let mut merged: Option<Facts> = None;
        for edge in incoming.iter().flat_map(|list| list.iter()) {
            let Some(facts) = edges.get(edge) else {
                continue;
            };
            match &mut merged {
                None => merged = Some(facts.clone()),
                Some(current) => {
                    let keys: Vec<i32> = current.keys().copied().collect();
                    for local in keys {
                        match (current.get(&local).copied(), facts.get(&local).copied()) {
                            (Some(fact), Some(other)) => match Self::meet(fact, other) {
                                Some(met) => {
                                    current.insert(local, met);
                                }
                                None => {
                                    current.remove(&local);
                                }
                            },
                            _ => {
                                current.remove(&local);
                            }
                        }
                    }
                }
            }
        }
        merged
    }

    fn meet(left: Fact, right: Fact) -> Option<Fact> {
        if left == right {
            Some(left)
        } else if Self::is_bit(left) && Self::is_bit(right) {
            Some(Fact::BOOLEAN)
        } else {
            None
        }
    }

    fn is_bit(fact: Fact) -> bool {
        fact.kind == FactKind::Boolean || matches!(fact.value, 0 | 1)
    }

    /// 可能带 0/1 事实的局部：bool 型的，或至少有一次赋的是旗标式的值。
    fn flag_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if matches!(target.ty, TypeConstraint::Integer { width: 1, .. })
                        || matches!(value.ty, TypeConstraint::Integer { width: 1, .. })
                        || Self::is_flag_value(value)
                    {
                        result.insert(*id);
                    }
                }
            }
        }
        result
    }

    fn address_taken_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Unary { operator, operand } = &node.kind {
                if matches!(operator.as_ref(), "&" | "ref" | "out") {
                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                        result.insert(*id);
                    }
                }
            }
        }
        result
    }

    /// 走一遍块里的语句，返回各条出边上的事实。
    fn transfer(
        block: &SemanticBlock,
        mut state: Facts,
        tracked: &HashSet<i32>,
        untracked: &HashSet<i32>,
        selectors: &HashSet<i32>,
    ) -> Vec<(Edge, Facts)> {
        let mut relations: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut results: Vec<(Edge, Facts)> = Vec::new();
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                        let fact = if !tracked.contains(target_id) || untracked.contains(target_id)
                        {
                            None
                        } else {
                            Self::assigned_fact(*target_id, value, &state, selectors)
                        };
                        match fact {
                            Some(known) => {
                                state.insert(*target_id, known);
                            }
                            None => {
                                state.remove(target_id);
                            }
                        }

                        let doomed: Vec<i32> = relations
                            .keys()
                            .copied()
                            .filter(|copy| {
                                *copy == *target_id || mentions_expr(&relations[copy], *target_id)
                            })
                            .collect();
                        for copy in doomed {
                            relations.remove(&copy);
                        }

                        if writes_memory(value) {
                            kill_memory_relations(&mut relations);
                        }

                        if !untracked.contains(target_id)
                            && matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if Self::is_comparison(operator))
                            && !mentions(value, *target_id)
                            && !writes_memory(value)
                        {
                            relations.insert(*target_id, (**value).clone());
                        }
                    }
                }
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    let decided = Self::evaluate(condition, &state);
                    let decided_nonzero = matches!(decided, Some(fact) if fact.kind == FactKind::Constant && fact.value != 0);
                    let decided_zero = matches!(decided, Some(fact) if fact.kind == FactKind::Constant && fact.value == 0);
                    let decided_constant =
                        matches!(decided, Some(fact) if fact.kind == FactKind::Constant);
                    if !decided_constant || decided_nonzero {
                        results.push((
                            Edge {
                                from: block.id,
                                arm: EdgeArm::True,
                            },
                            Self::refine(&state, &relations, condition, true),
                        ));
                    }
                    if !decided_constant || decided_zero {
                        results.push((
                            Edge {
                                from: block.id,
                                arm: EdgeArm::False,
                            },
                            Self::refine(&state, &relations, condition, false),
                        ));
                    }
                    return results;
                }
                SemanticStatementKind::Branch { .. } => {
                    results.push((
                        Edge {
                            from: block.id,
                            arm: EdgeArm::Jump,
                        },
                        state,
                    ));
                    return results;
                }
                _ => {
                    // 字段 / 元素写、调用语句、store：都可能改到比较读的内存。
                    kill_memory_relations(&mut relations);
                }
            }
        }
        results
    }

    fn refine(
        state: &Facts,
        relations: &HashMap<i32, SemanticExpression>,
        condition: &SemanticExpression,
        positive: bool,
    ) -> Facts {
        let mut refined = state.clone();
        Self::learn(&mut refined, relations, condition, positive);
        refined
    }

    /// 条件取值为 positive 时能定下的局部。
    fn learn(
        state: &mut Facts,
        relations: &HashMap<i32, SemanticExpression>,
        condition: &SemanticExpression,
        positive: bool,
    ) {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::learn(state, relations, operand, !positive);
                return;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&&" && positive => {
                Self::learn(state, relations, left, true);
                Self::learn(state, relations, right, true);
                return;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "||" && !positive => {
                Self::learn(state, relations, left, false);
                Self::learn(state, relations, right, false);
                return;
            }
            _ => {}
        }

        if let Some(local_expr) = Self::boolean_local(condition, true) {
            // 只有已知是 0/1 的局部，「非零」才等于「是 1」。
            if Self::is_boolean(state, &local_expr) {
                state.insert(
                    local_id_of(&local_expr),
                    Fact::of(if positive { 1 } else { 0 }),
                );
            }
            return;
        }

        if let SemanticExpressionKind::Binary { operator, .. } = &condition.kind {
            if matches!(operator.as_ref(), "==" | "!=") {
                if let SemanticExpressionKind::Binary { left, right, .. } = &condition.kind {
                    if let Some((tested, bit)) = Self::try_local_against_bit(left, right) {
                        if Self::is_boolean(state, &tested) {
                            let equal = if operator.as_ref() == "==" {
                                positive
                            } else {
                                !positive
                            };
                            state.insert(
                                local_id_of(&tested),
                                Fact::of(if equal { bit } else { 1 - bit }),
                            );
                            return;
                        }
                    }
                }
            }
        }

        let SemanticExpressionKind::Binary { operator, .. } = &condition.kind else {
            return;
        };
        if !Self::is_comparison(operator) {
            return;
        }

        for (copy, relation) in relations {
            let SemanticExpressionKind::Binary { .. } = &relation.kind else {
                continue;
            };
            if Self::equivalent(relation, condition) {
                state.insert(*copy, Fact::of(if positive { 1 } else { 0 }));
            } else if let Some(negated) = Self::negate(relation) {
                if Self::equivalent(&negated, condition) {
                    state.insert(*copy, Fact::of(if positive { 0 } else { 1 }));
                }
            }
        }
    }

    fn is_boolean(state: &Facts, local: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        match state.get(id) {
            Some(fact) => fact.kind == FactKind::Boolean || matches!(fact.value, 0 | 1),
            None => matches!(local.ty, TypeConstraint::Integer { width: 1, .. }),
        }
    }

    fn try_local_against_bit(
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        if let Some(r) = Self::literal(right) {
            if matches!(r, 0 | 1) {
                if let Some(l) = Self::boolean_local(left, r == 0) {
                    return Some((l, r));
                }
            }
        }
        if let Some(lv) = Self::literal(left) {
            if matches!(lv, 0 | 1) {
                if let Some(r) = Self::boolean_local(right, lv == 0) {
                    return Some((r, lv));
                }
            }
        }
        None
    }

    /// 0/1 局部外面包着的 `& 1` 与位宽转换：对 0/1 值都是恒等。
    fn boolean_local(
        expression: &SemanticExpression,
        sign_change_allowed: bool,
    ) -> Option<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => Some(expression.clone()),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                if Self::literal(right) == Some(1) {
                    Self::boolean_local(left, sign_change_allowed)
                } else if Self::literal(left) == Some(1) {
                    Self::boolean_local(right, sign_change_allowed)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "zero_extend" | "truncate")
                && matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 1) =>
            {
                Self::boolean_local(operand, sign_change_allowed)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "sign_extend" | "int_convert" | "cast")
                && sign_change_allowed
                && matches!(&expression.ty, TypeConstraint::Integer { .. }) =>
            {
                Self::boolean_local(operand, sign_change_allowed)
            }
            _ => None,
        }
    }

    // ------------------------------------------------------------------ 求值

    /// 只求 0 / 1：比较的结果、bool 型的值、0 / 1 之间的位运算。别的值一律不知道。
    fn evaluate(expression: &SemanticExpression, state: &Facts) -> Option<Fact> {
        Self::evaluate_inner(expression, state)
    }

    fn evaluate_inner(expression: &SemanticExpression, state: &Facts) -> Option<Fact> {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => Self::literal(expression)
                .and_then(|value| matches!(value, 0 | 1).then(|| Fact::of(value))),
            SemanticExpressionKind::Local { id, .. } => match state.get(id) {
                Some(fact) => Some(*fact),
                None => matches!(expression.ty, TypeConstraint::Integer { width: 1, .. })
                    .then_some(Fact::BOOLEAN),
            },
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if operator.as_ref() == "!" => match Self::evaluate_inner(operand, state) {
                Some(fact) if fact.kind == FactKind::Constant && matches!(fact.value, 0 | 1) => {
                    Some(Fact::of(1 - fact.value))
                }
                Some(fact) if fact.kind == FactKind::Boolean => Some(Fact::BOOLEAN),
                _ => None,
            },
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "cast"
            ) && matches!(&expression.ty,
                        TypeConstraint::Integer { width, .. } if *width > 1
                            || matches!(*width, 1) && !matches!(&expression.ty, TypeConstraint::Integer { signedness: Signedness::Signed, .. })) =>
            {
                let converted = Self::evaluate_inner(operand, state)?;
                let wide =
                    matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width >= 8);
                (Self::is_bit(converted) || wide).then_some(converted)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if Self::is_comparison(operator) => {
                if let (Some(l), Some(r)) = (
                    Self::compared_value(left, state),
                    Self::compared_value(right, state),
                ) {
                    if l.kind == FactKind::Constant
                        && r.kind == FactKind::Constant
                        && !Self::is_signed_bit(&left.ty)
                        && !Self::is_signed_bit(&right.ty)
                    {
                        return Some(Fact::of(if Self::compare(operator, l.value, r.value) {
                            1
                        } else {
                            0
                        }));
                    }
                }
                Some(Fact::BOOLEAN)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | "|" | "^" | "&&" | "||") => {
                let left_fact = Self::evaluate_inner(left, state);
                let right_fact = Self::evaluate_inner(right, state);
                if let (Some(a), Some(b)) = (left_fact, right_fact) {
                    if a.kind == FactKind::Constant && b.kind == FactKind::Constant {
                        let value = match operator.as_ref() {
                            "&" | "&&" => a.value & b.value,
                            "|" | "||" => a.value | b.value,
                            _ => a.value ^ b.value,
                        };
                        return Some(Fact::of(value));
                    }
                }
                // `0 & x` 不管 x 是什么都是 0。
                if matches!(operator.as_ref(), "&" | "&&")
                    && (matches!(left_fact, Some(f) if f.kind == FactKind::Constant && f.value == 0)
                        || matches!(right_fact, Some(f) if f.kind == FactKind::Constant && f.value == 0))
                {
                    return Some(Fact::of(0));
                }
                // `1 & x` 不管 x 是什么都只能是 0 或 1；x 已知时就是 x。
                if operator.as_ref() == "&"
                    && matches!(left_fact, Some(f) if f.kind == FactKind::Constant && f.value == 1)
                {
                    return Some(right_fact.unwrap_or(Fact::BOOLEAN));
                }
                if operator.as_ref() == "&"
                    && matches!(right_fact, Some(f) if f.kind == FactKind::Constant && f.value == 1)
                {
                    return Some(left_fact.unwrap_or(Fact::BOOLEAN));
                }
                if left_fact.is_some() && right_fact.is_some() {
                    Some(Fact::BOOLEAN)
                } else {
                    None
                }
            }
            _ => matches!(expression.ty, TypeConstraint::Integer { width: 1, .. })
                .then_some(Fact::BOOLEAN),
        }
    }

    /// 比较的操作数：另一边是选择子时字面量可以不是 0 / 1（`num == 4`）。
    fn compared_value(operand: &SemanticExpression, state: &Facts) -> Option<Fact> {
        Self::evaluate_inner(operand, state).or_else(|| {
            Self::literal(operand).and_then(|value| {
                ((0..=MAXIMUM_SELECTOR).contains(&value)).then(|| Fact::of(value))
            })
        })
    }

    fn literal(expression: &SemanticExpression) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
                ConstValue::F32(_) | ConstValue::F64(_) => None,
                _ => {
                    if matches!(expression.ty, TypeConstraint::Float { .. }) {
                        None
                    } else {
                        const_int64(value)
                    }
                }
            },
            _ => None,
        }
    }

    fn is_signed_bit(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Signed,
                ..
            }
        )
    }

    fn compare(operator: &str, left: i64, right: i64) -> bool {
        match operator {
            "==" => left == right,
            "!=" => left != right,
            "<" => left < right,
            "<=" => left <= right,
            ">" => left > right,
            _ => left >= right,
        }
    }

    fn is_comparison(operator: &str) -> bool {
        matches!(operator, "==" | "!=" | "<" | "<=" | ">" | ">=")
    }

    // ------------------------------------------------------------------ 比较的等价与否定

    /// 比较的否定。`==` / `!=` 互为否定对任何类型都成立；有序比较只在整数上成立。
    fn negate(comparison: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &comparison.kind
        else {
            return None;
        };
        let negated = match operator.as_ref() {
            "==" => "!=",
            "!=" => "==",
            "<" => ">=",
            ">=" => "<",
            "<=" => ">",
            ">" => "<=",
            _ => return None,
        };
        if !matches!(operator.as_ref(), "==" | "!=") && !Self::is_integer_comparison(comparison) {
            return None;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(negated),
                left: left.clone(),
                right: right.clone(),
            },
            ty: comparison.ty.clone(),
            evidence: comparison.evidence.clone(),
        })
    }

    fn is_integer_comparison(comparison: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Binary { left, right, .. } = &comparison.kind else {
            return false;
        };
        !matches!(left.ty, TypeConstraint::Float { .. })
            && !matches!(right.ty, TypeConstraint::Float { .. })
            && (matches!(left.ty, TypeConstraint::Integer { .. })
                || matches!(right.ty, TypeConstraint::Integer { .. }))
    }

    /// 两次比较判的是同一件事：规范成「左 < 右」/「左 <= 右」/「==」/「!=」后操作数一样。
    fn equivalent(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let (Some(a), Some(b)) = (Self::canonical(left), Self::canonical(right)) else {
            return false;
        };
        a.0 == b.0
            && Self::comparison_signedness(left) == Self::comparison_signedness(right)
            && ((Self::same_value(&a.1, &b.1) && Self::same_value(&a.2, &b.2))
                || (matches!(a.0.as_ref(), "==" | "!=")
                    && Self::same_value(&a.1, &b.2)
                    && Self::same_value(&a.2, &b.1)))
    }

    fn canonical(
        comparison: &SemanticExpression,
    ) -> Option<(Arc<str>, SemanticExpression, SemanticExpression)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &comparison.kind
        else {
            return None;
        };
        let (op, left_expr, right_expr): (Arc<str>, SemanticExpression, SemanticExpression) =
            match operator.as_ref() {
                ">" => (Arc::from("<"), (**right).clone(), (**left).clone()),
                ">=" => (Arc::from("<="), (**right).clone(), (**left).clone()),
                same => (Arc::from(same), (**left).clone(), (**right).clone()),
            };
        if matches!(op.as_ref(), "==" | "!=") {
            return Some((op, left_expr, right_expr));
        }
        if !Self::is_integer_comparison(comparison) {
            return None;
        }

        // a <= k  ⇔  a < k+1；k <= a  ⇔  k-1 < a。
        if op.as_ref() == "<=" {
            if let Some(upper) = Self::literal(&right_expr) {
                if (0..i32::MAX as i64).contains(&upper)
                    && matches!(right_expr.kind, SemanticExpressionKind::Constant { .. })
                {
                    let bumped = with_const_value(&right_expr, ConstValue::I64(upper + 1));
                    return Some((Arc::from("<"), left_expr, bumped));
                }
            }
            if let Some(lower) = Self::literal(&left_expr) {
                if (1..=i32::MAX as i64).contains(&lower)
                    && matches!(left_expr.kind, SemanticExpressionKind::Constant { .. })
                {
                    let bumped = with_const_value(&left_expr, ConstValue::I64(lower - 1));
                    return Some((Arc::from("<"), bumped, right_expr));
                }
            }
        }
        Some((op, left_expr, right_expr))
    }

    /// 比较的符号性在操作数类型上：有一边是无符号就按无符号比。
    fn comparison_signedness(comparison: &SemanticExpression) -> Option<Signedness> {
        let SemanticExpressionKind::Binary { left, right, .. } = &comparison.kind else {
            return None;
        };
        let signedness_of = |ty: &TypeConstraint| match ty {
            TypeConstraint::Integer { signedness, .. } => Some(*signedness),
            _ => None,
        };
        if signedness_of(&left.ty) == Some(Signedness::Unsigned)
            || signedness_of(&right.ty) == Some(Signedness::Unsigned)
        {
            Some(Signedness::Unsigned)
        } else if signedness_of(&left.ty) == Some(Signedness::Signed)
            || signedness_of(&right.ty) == Some(Signedness::Signed)
        {
            Some(Signedness::Signed)
        } else {
            None
        }
    }

    fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) => {
                matches!((Self::literal(left), Self::literal(right)), (Some(a), Some(b)) if a == b)
            }
            (
                SemanticExpressionKind::Field {
                    key: ak,
                    receiver: ar,
                    is_static: as_,
                },
                SemanticExpressionKind::Field {
                    key: bk,
                    receiver: br,
                    is_static: bs,
                },
            ) => {
                ak == bk
                    && as_ == bs
                    && match (ar, br) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_value(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Unary {
                    operator: ao,
                    operand: a,
                    ..
                },
                SemanticExpressionKind::Unary {
                    operator: bo,
                    operand: b,
                    ..
                },
            ) => ao == bo && Self::same_width(&left.ty, &right.ty) && Self::same_value(a, b),
            (
                SemanticExpressionKind::Binary {
                    operator: ao,
                    left: al,
                    right: ar,
                    ..
                },
                SemanticExpressionKind::Binary {
                    operator: bo,
                    left: bl,
                    right: br,
                    ..
                },
            ) => ao == bo && Self::same_value(al, bl) && Self::same_value(ar, br),
            _ => false,
        }
    }

    fn same_width(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    ..
                },
            ) => aw == bw && asg == bsg,
            _ => left.variant_name() == right.variant_name(),
        }
    }
}

fn same_facts(left: &Facts, right: &Facts) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .all(|(id, fact)| right.get(id).is_some_and(|other| other == fact))
}

fn mentions(expression: &SemanticExpression, local: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
}

fn mentions_expr(expression: &SemanticExpression, local: i32) -> bool {
    mentions(expression, local)
}

fn local_id_of(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

fn writes_memory(expression: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| writes_memory_node(node))
}

fn writes_memory_node(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. }
            | SemanticExpressionKind::Unknown { .. }
    )
}

/// 读内存的比较（字段 / 元素）遇到可能写内存的语句就作废。
fn kill_memory_relations(relations: &mut HashMap<i32, SemanticExpression>) {
    let doomed: Vec<i32> = relations
        .iter()
        .filter(|(_, relation)| {
            SemanticExpressionWalk::all(Some(&Arc::new((*relation).clone())))
                .iter()
                .any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
                })
        })
        .map(|(copy, _)| *copy)
        .collect();
    for copy in doomed {
        relations.remove(&copy);
    }
}

fn with_const_value(expression: &SemanticExpression, value: ConstValue) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    }
}

/// 转发到已移植的 `SemanticSubstitution.CountUses`（IndexMap 版经桥转换；
/// 赋值目标是写，不算使用）。
fn count_uses_statement(statement: &SemanticStatement, uses: &mut HashMap<i32, i32>) {
    let mut index_uses: indexmap::IndexMap<i32, i32> =
        uses.iter().map(|(id, count)| (*id, *count)).collect();
    super::semantic_substitution::SemanticSubstitution::count_uses_statement(
        statement,
        &mut index_uses,
    );
    uses.clear();
    uses.extend(index_uses);
}
