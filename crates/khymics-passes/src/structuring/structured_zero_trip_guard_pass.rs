//! Port of `Khymics.Decompiler/Structuring/StructuredZeroTripGuardPass.cs` (753 lines):
//! for 前面多余的零次守卫去掉：`if (n < 1) { return 0; } int num = 0; for (int i = 0; i < n; i++) { … } return num;`
//! （BombManager.BombsNonUsedCount；源码 `int count = 0; for (…) …; return count;`）。LLVM 把 for 旋转成 do-while 时首轮测试提成了守卫，
//! 守卫成立时一圈都不跑、直接落到循环后的 return——那个 return 被复制进了守卫，返回的是循环前的初值。四个游戏五十多处同形
//! （`if (array.Length < 1) return ""; … for (i < array.Length)`、`if (segments < 1) return; for …`）。
//!
//! 判据：块里 `if (c) { return R; }`（无 else），之后到 for 之间只有给局部赋常量 / 零值占位 / 局部 / 形参 / 守卫读过的上界算出来的值
//! （守卫一去，c 成立时它们也要执行，不能多出异常或副作用），for 的初值也是；for 之后紧接最后一句 `return E`，或 for 是块的末句、
//! 落出这个块之后接着就是 `return E` / 方法结束（if 的臂接着执行的是这条 if 之后那段：SplineComputer 的
//! `if (…) { n = nodes.Length; if (n < 1) return null; for (…) … } return null;`；循环体、switch、try 说不准）。
//! 把那几句赋值与循环变量的初值代进 for 的首轮测试，它与 ¬c 按「同一个上界 ≥ 常数」说的是同一个上界（两次比较同为有符号、同宽），
//! 且 c 成立时首轮必不成立；E 代进同样的值后与 R 相同（结构相同，或都是零值：作用域提升给局部补的 `x = default` 与守卫的
//! `return false`）。去掉守卫：c 成立时先做那几句赋值、首轮不过、落到同一个 return；
//! 上界照旧只求值一次（原来守卫那次，就是现在首轮测试那次）。不绑类型名、方法名或 Unity 版本。
//!
//! 守卫的另一种形状是 if / else：`if (n >= 1) { acc = 0; for (…) …; num = (float)acc; } else { num = 0f; }`
//! （GameManager.GetInitializationProgress；源码 `int count = 0; foreach (…) …;`）。else 臂是 LLVM 在零次路径上把循环后那段做了
//! 常量传播的特化副本。循环臂是「赋值 P；for；后段 Q」，¬c 推出首轮不成立（判据同上）；从 if 之前同块的常量前缀出发，分别在零次路径上
//! 符号执行 P;Q（跳过循环）与 else 臂——只放行无副作用、抛不出异常的局部赋值，后段里条件折成常量的 if 只走取到的那臂——每个活出局部
//! 的终值都相同（只活在某一臂里的临时量不比），就用循环臂换掉整条 if：c 不成立时 P、Q 照样只是这些赋值，结果与 else 臂一致。
//!
//! NOTE(port): C# 的 `ForLoopResugaringPass.IsPureBound / TryAsBoundAtLeast / Substitute / SameBound`
//! （internal static）直接取自 `for_loop_resugaring_pass.rs` 的 `pub(crate)` 自由函数（同一实现，
//! 原本地镜像已删）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::for_loop_resugaring_pass::{
    is_pure_bound, same_bound, substitute, try_as_bound_at_least,
};
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredZeroTripGuardPass : IStructuredResugaringPass`。
pub struct StructuredZeroTripGuardPass;

/// 落出一个块之后紧接着执行的：方法结束（等于空 return）、一句 `return E`，或说不准。
#[derive(Clone)]
struct Fallthrough {
    known: bool,
    value: Option<Arc<SemanticExpression>>,
}

impl Fallthrough {
    fn unknown() -> Self {
        Self {
            known: false,
            value: None,
        }
    }

    fn end() -> Self {
        Self {
            known: true,
            value: None,
        }
    }
}

/// 整个体里各局部出现的次数，与取过地址的局部（经指针写的值追不到）。
struct Census {
    counts: HashMap<i32, i32>,
    escaped: HashSet<i32>,
}

impl Census {
    fn of(body: &StructuredStatement) -> Self {
        let mut escaped: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                && matches!(operator.as_ref(), "&" | "ref" | "out")
                && let SemanticExpressionKind::Local { id, .. } = &operand.kind
            {
                escaped.insert(*id);
            }
        }
        Self {
            counts: Self::local_counts(body),
            escaped,
        }
    }

    fn local_counts(statement: &StructuredStatement) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *counts.entry(*id).or_insert(0) += 1;
            }
        }
        counts
    }
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

impl IStructuredResugaringPass for StructuredZeroTripGuardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body, &Fallthrough::end(), &Census::of(&body)))
    }
}

impl StructuredZeroTripGuardPass {
    /// 块里第 `at` 句执行完、落到后面时接着执行什么：后面没有了就是块自己的去向；只剩空 return、或只剩一句 return E。
    fn after(statements: &[StructuredStatement], at: usize, outer: &Fallthrough) -> Fallthrough {
        if at + 1 == statements.len() {
            return outer.clone();
        }
        if statements[at + 1..].iter().all(|statement| {
            matches!(
                statement,
                StructuredStatement::Semantic {
                    statement: sem,
                    ..
                } if matches!(&sem.kind, SemanticStatementKind::Return { value: None })
            )
        }) {
            return Fallthrough::end();
        }
        if at + 2 == statements.len()
            && let StructuredStatement::Semantic { statement: sem, .. } = &statements[at + 1]
            && let SemanticStatementKind::Return { value: Some(value) } = &sem.kind
        {
            return Fallthrough {
                known: true,
                value: Some(value.clone()),
            };
        }
        Fallthrough::unknown()
    }

    fn block(
        block: &StructuredStatement,
        fallthrough: &Fallthrough,
        census: &Census,
    ) -> StructuredStatement {
        let original = block_items(block);
        let mut statements: Vec<StructuredStatement> = original
            .iter()
            .enumerate()
            .map(|(at, statement)| {
                Self::nested(statement, census, &Self::after(&original, at, fallthrough))
            })
            .collect();
        let mut changed = statements
            .iter()
            .zip(original.iter())
            .any(|(statement, before)| statement != before);
        let mut index = statements.len();
        while index > 0 {
            index -= 1;
            if Self::is_redundant_guard(&statements, index, fallthrough) {
                statements.remove(index);
                changed = true;
            } else if let Some(loop_arm) = Self::specialized_else(&statements, index, census) {
                statements.remove(index);
                for (offset, piece) in block_items(&loop_arm).into_iter().enumerate() {
                    statements.insert(index + offset, piece);
                }
                changed = true;
            }
        }
        if changed {
            StructuredStatementFactory::block(statements)
        } else {
            block.clone()
        }
    }

    /// if / else 形的零次守卫（见类型注释）：循环在 then 臂时条件 c 就是「会进循环」，在 else 臂时取反。成立时返回替换整条 if 的循环臂。
    fn specialized_else(
        statements: &[StructuredStatement],
        index: usize,
        census: &Census,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            ..
        } = &statements[index]
        else {
            return None;
        };
        if !is_pure_bound(condition) && !Self::is_pure_comparison(condition) {
            return None;
        }
        let prefix = Self::constant_prefix(statements, index, census);
        if Self::loop_arm_covers(then, otherwise, condition, &prefix, census) {
            return Some((**then).clone());
        }
        let negated = StructuredStatementFactory::negate(condition);
        if Self::loop_arm_covers(otherwise, then, &negated, &prefix, census) {
            return Some((**otherwise).clone());
        }
        None
    }

    fn loop_arm_covers(
        loop_arm: &StructuredStatement,
        other: &StructuredStatement,
        runs: &Arc<SemanticExpression>,
        prefix: &HashMap<i32, Arc<SemanticExpression>>,
        census: &Census,
    ) -> bool {
        // 循环臂：P（局部赋值）、for、Q。
        let arm = block_items(loop_arm);
        let mut cursor = 0;
        while cursor < arm.len()
            && matches!(
                &arm[cursor],
                StructuredStatement::Semantic { statement: sem, .. }
                    if matches!(&sem.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. }))
            )
        {
            cursor += 1;
        }
        if cursor >= arm.len() {
            return false;
        }
        let StructuredStatement::For {
            initializer,
            condition: loop_condition,
            extra_initializers,
            ..
        } = &arm[cursor]
        else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: iterator,
            value: initial,
        } = &initializer.kind
        else {
            return false;
        };
        let Some(iterator_id) = local_id(iterator) else {
            return false;
        };
        if !extra_initializers.is_empty()
            || StructuredLabels::contains_label(other)
            || !Self::is_inert_value(initial)
            || Self::signed_comparison_width(runs).is_none()
        {
            return false;
        }
        let Some(width) = Self::signed_comparison_width(runs) else {
            return false;
        };
        let Some((tested, tested_at_least)) = try_as_bound_at_least(runs) else {
            return false;
        };
        let before: Vec<StructuredStatement> = arm[..cursor].to_vec();
        let after: Vec<StructuredStatement> = arm[cursor + 1..].to_vec();
        let mut taken: HashMap<i32, Arc<SemanticExpression>> = prefix.clone();
        if !Self::simulate(&before, &mut taken) {
            return false;
        }
        // ¬c 推出首轮不成立：c 是 B ≥ m'、首轮是 B ≥ m，首轮成立就有 c（m ≥ m'）。
        let mut entry: HashMap<i32, Arc<SemanticExpression>> = taken.clone();
        entry.insert(iterator_id, Self::fold(substitute(initial, &taken)));
        let first = substitute(loop_condition, &entry);
        let Some((bound, at_least)) = try_as_bound_at_least(&first) else {
            return false;
        };
        if Self::signed_comparison_width(&first) != Some(width)
            || !same_bound(&bound, &tested)
            || tested_at_least > at_least
        {
            return false;
        }
        let mut skipped: HashMap<i32, Arc<SemanticExpression>> = entry;
        let mut elsewhere: HashMap<i32, Arc<SemanticExpression>> = prefix.clone();
        let other_statements = block_items(other);
        if !Self::simulate(&after, &mut skipped)
            || !Self::simulate(&other_statements, &mut elsewhere)
        {
            return false;
        }
        // 两臂里出现过的每个局部，零次路径上两边的终值都得相同（只读的两边都没写，自然相同）；
        // 只活在某一臂里的临时量（循环变量也在其中）if 之后没人读，不比。
        let loop_counts = Census::local_counts(loop_arm);
        let other_counts = Census::local_counts(other);
        let mut ids: Vec<i32> = loop_counts.keys().copied().collect();
        ids.extend(other_counts.keys().copied());
        for id in ids {
            let total = census.counts.get(&id).copied().unwrap_or(0);
            if loop_counts.get(&id).copied().unwrap_or(0) != total
                && other_counts.get(&id).copied().unwrap_or(0) != total
                && !Self::same_final(id, &skipped, &elsewhere, prefix)
            {
                return false;
            }
        }
        true
    }

    /// 语句（含嵌套）里被整颗写的局部：赋值目标、for 的初值 / 步进、foreach 的元素。
    fn written(statement: &StructuredStatement) -> Vec<i32> {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
                SemanticStatementKind::Assign { target, .. } => {
                    local_id(target).into_iter().collect()
                }
                _ => Vec::new(),
            },
            StructuredStatement::Block { .. } => block_items(statement)
                .iter()
                .flat_map(Self::written)
                .collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut out = Self::written(then);
                if let Some(otherwise) = otherwise {
                    out.extend(Self::written(otherwise));
                }
                out
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::Using { body, .. } => Self::written(body),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                let mut out = Self::written(body);
                if let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                    && let Some(id) = local_id(target)
                {
                    out.push(id);
                }
                if extra_initializers.is_empty() {
                    // C# `IsDefaultOrEmpty ? [] : …`，空表贡献为空。
                } else {
                    for extra in extra_initializers.iter() {
                        if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                            && let Some(id) = local_id(target)
                        {
                            out.push(id);
                        }
                    }
                }
                if let SemanticStatementKind::Assign { target, .. } = &iterator.kind
                    && let Some(id) = local_id(target)
                {
                    out.push(id);
                }
                if !extra_iterators.is_empty() {
                    for extra in extra_iterators.iter() {
                        if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                            && let Some(id) = local_id(target)
                        {
                            out.push(id);
                        }
                    }
                }
                out
            }
            StructuredStatement::ForEach { item, body, .. } => {
                let mut out = Self::written(body);
                if let Some(item) = item
                    && let Some(id) = local_id(item)
                {
                    out.push(id);
                }
                out
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let mut out: Vec<i32> = Vec::new();
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        out.extend(Self::written(body));
                    }
                }
                out.extend(Self::written(default));
                out
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .flat_map(Self::written)
                .collect(),
            _ => Vec::new(),
        }
    }

    /// if 之前同块里一路赋成常量、之后没再被写的局部（被嵌套语句写过、取过地址的不算）：零次路径上它们的值是已知的。
    fn constant_prefix(
        statements: &[StructuredStatement],
        index: usize,
        census: &Census,
    ) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut known: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for cursor in 0..index {
            if let StructuredStatement::Semantic { statement: sem, .. } = &statements[cursor]
                && let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let Some(target_id) = local_id(target)
            {
                if matches!(value.kind, SemanticExpressionKind::Constant { .. })
                    && !census.escaped.contains(&target_id)
                {
                    known.insert(target_id, value.clone());
                } else {
                    known.remove(&target_id);
                }
                continue;
            }
            for id in Self::written(&statements[cursor]) {
                known.remove(&id);
            }
        }
        known
    }

    /// 零次路径上顺序执行这些语句：只有无副作用、抛不出异常的局部赋值，和条件折成常量的 if（只走取到的那臂）。执行不了返回 false。
    fn simulate(
        statements: &[StructuredStatement],
        state: &mut HashMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        for statement in statements {
            match statement {
                StructuredStatement::Semantic { statement: sem, .. } => {
                    let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                        if StructuredContinuation::is_invisible(statement) {
                            continue;
                        }
                        return false;
                    };
                    let Some(target_id) = local_id(target) else {
                        return false;
                    };
                    if !Self::is_inert_value(value) {
                        return false;
                    }
                    let folded = Self::fold(substitute(value, state));
                    state.insert(target_id, folded);
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    ..
                } if Self::is_inert_value(condition)
                    && Self::truth(&Self::fold(substitute(condition, state))).is_some() =>
                {
                    let truth = Self::truth(&Self::fold(substitute(condition, state)))
                        .expect("guard checked Some");
                    let arm: Option<&StructuredStatement> = if truth {
                        Some(then.as_ref())
                    } else {
                        otherwise.as_deref()
                    };
                    if let Some(arm) = arm {
                        let arm_statements = block_items(arm);
                        if !Self::simulate(&arm_statements, state) {
                            return false;
                        }
                    }
                }
                other if StructuredContinuation::is_invisible(other) => {}
                _ => return false,
            }
        }
        true
    }

    /// 两条路走完之后局部 `id` 的值相同：都没写就都是进 if 之前那颗。
    fn same_final(
        id: i32,
        left: &HashMap<i32, Arc<SemanticExpression>>,
        right: &HashMap<i32, Arc<SemanticExpression>>,
        prefix: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let a = left.get(&id);
        let b = right.get(&id);
        if a.is_none() && b.is_none() {
            return true;
        }
        let a_value: Arc<SemanticExpression> = match a {
            Some(value) => value.clone(),
            None => match prefix.get(&id) {
                Some(value) => value.clone(),
                None => Self::unchanged(id, b.expect("at least one side wrote it")),
            },
        };
        let b_value: Arc<SemanticExpression> = match b {
            Some(value) => value.clone(),
            None => match prefix.get(&id) {
                Some(value) => value.clone(),
                None => Self::unchanged(id, &a_value),
            },
        };
        Self::same_value(&a_value, &b_value)
    }

    /// 没写过的局部就是它自己：拿对面那颗值里同号的局部节点来比（对面就是 `x = x` 才相同）。
    fn unchanged(id: i32, other: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if local_id(other) == Some(id) {
            return other.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from("unchanged"),
                address: None,
            },
            ty: other.ty.clone(),
            evidence: other.evidence.clone(),
        })
    }

    fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if let (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Constant { .. }) =
            (&left.kind, &right.kind)
        {
            return Self::same_constant(left, right);
        }
        !matches!(left.kind, SemanticExpressionKind::Unknown { .. })
            && StructuralEquality::equal_expression(left, right)
    }

    /// 零次路径上会执行、却不能多出副作用或异常的值：常量、局部、形参、零值占位、this 上的字段与值类型里的字段（内联在值里，
    /// 读它抛不出；静态字段可能触发类初始化，不收），以及它们之间的转换和不含整数除法 / 取余的运算。
    fn is_inert_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => name.as_ref() == "Default" && arguments.is_empty(),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                (matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index == -1))
                    || (matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        && Self::is_inert_value(receiver))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                matches!(
                    operator.as_ref(),
                    "-" | "~"
                        | "!"
                        | "cast"
                        | "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "float_convert"
                        | "float_extend"
                        | "float_truncate"
                ) && Self::is_inert_value(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    && Self::is_inert_value(left)
                    && Self::is_inert_value(right)
            }
            _ => false,
        }
    }

    fn truth(condition: &SemanticExpression) -> Option<bool> {
        match &condition.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(flag),
                ..
            } => Some(*flag),
            SemanticExpressionKind::Constant { .. } => {
                Self::try_integer_opt(condition).map(|value| value != 0)
            }
            _ => None,
        }
    }

    /// 常量上的转换、比较与加减乘（整数按类型位宽回绕，浮点按 IEEE），自底向上折。
    fn fold(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            expression,
            &|node: Arc<SemanticExpression>| match &node.kind {
                SemanticExpressionKind::Unary { operand, .. }
                    if matches!(operand.kind, SemanticExpressionKind::Constant { .. }) =>
                {
                    Self::convert(operand, &node).unwrap_or(node)
                }
                SemanticExpressionKind::Binary { left, right, .. }
                    if matches!(left.kind, SemanticExpressionKind::Constant { .. })
                        && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
                {
                    Self::combine(left, right, &node).unwrap_or(node)
                }
                _ => node,
            },
            false,
        )
    }

    fn convert(
        operand: &SemanticExpression,
        unary: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Unary { operator, .. } = &unary.kind else {
            return None;
        };
        if !matches!(
            operator.as_ref(),
            "-" | "cast"
                | "sign_extend"
                | "zero_extend"
                | "truncate"
                | "float_convert"
                | "float_extend"
                | "float_truncate"
        ) {
            return None;
        }
        let negate = operator.as_ref() == "-";
        if let TypeConstraint::Float { width, .. } = &unary.ty {
            let float_width = *width;
            let mut number: Option<f64> = None;
            if let Some(real) = Self::try_float(operand) {
                number = Some(real);
            } else if !negate {
                if let Some(whole) = Self::try_integer_opt(operand) {
                    number = Some(whole as f64);
                }
            }
            let value = number?;
            let value = if negate { -value } else { value };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: if float_width == 32 {
                        ConstValue::F32(value as f32)
                    } else {
                        ConstValue::F64(value)
                    },
                    written_to_register: false,
                },
                ty: unary.ty.clone(),
                evidence: unary.evidence.clone(),
            }));
        }
        if let TypeConstraint::Integer {
            width, signedness, ..
        } = &unary.ty
            && operator.as_ref() != "float_convert"
            && let Some(integer) = Self::try_integer_opt(operand)
        {
            let signed = *signedness != Signedness::Unsigned;
            let bits = SemanticConstants::low_bits(
                if negate {
                    integer.wrapping_neg()
                } else {
                    integer
                },
                *width,
                signed && operator.as_ref() != "zero_extend",
            );
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(bits),
                    written_to_register: false,
                },
                ty: unary.ty.clone(),
                evidence: unary.evidence.clone(),
            }));
        }
        None
    }

    fn combine(
        left: &SemanticExpression,
        right: &SemanticExpression,
        binary: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary { operator, .. } = &binary.kind else {
            return None;
        };
        let make_bool = |truth: bool| {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(truth),
                    written_to_register: false,
                },
                ty: binary.ty.clone(),
                evidence: binary.evidence.clone(),
            }))
        };
        if let (Some(a), Some(b)) = (Self::try_float(left), Self::try_float(right)) {
            let compared: Option<bool> = match operator.as_ref() {
                "==" => Some(a == b),
                "!=" => Some(a != b),
                "<" => Some(a < b),
                "<=" => Some(a <= b),
                ">" => Some(a > b),
                ">=" => Some(a >= b),
                _ => None,
            };
            if let Some(truth) = compared {
                return make_bool(truth);
            }
            let computed: Option<f64> = match operator.as_ref() {
                "+f" | "+" => Some(a + b),
                "-f" | "-" => Some(a - b),
                "*f" | "*" => Some(a * b),
                "/f" => Some(a / b),
                _ => None,
            };
            let value = computed?;
            if let TypeConstraint::Float { width, .. } = &binary.ty {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: if *width == 32 {
                            ConstValue::F32(value as f32)
                        } else {
                            ConstValue::F64(value)
                        },
                        written_to_register: false,
                    },
                    ty: binary.ty.clone(),
                    evidence: binary.evidence.clone(),
                }));
            }
            return None;
        }
        if let (Some(x), Some(y)) = (Self::try_integer_opt(left), Self::try_integer_opt(right))
            && Self::unsigned_of(&left.ty) == Self::unsigned_of(&right.ty)
        {
            let unsigned = Self::unsigned_of(&left.ty);
            let compared: Option<bool> = match operator.as_ref() {
                "==" => Some(x == y),
                "!=" => Some(x != y),
                "<" => Some(if unsigned {
                    (x as u64) < (y as u64)
                } else {
                    x < y
                }),
                "<=" => Some(if unsigned {
                    (x as u64) <= (y as u64)
                } else {
                    x <= y
                }),
                ">" => Some(if unsigned {
                    (x as u64) > (y as u64)
                } else {
                    x > y
                }),
                ">=" => Some(if unsigned {
                    (x as u64) >= (y as u64)
                } else {
                    x >= y
                }),
                _ => None,
            };
            if let Some(truth) = compared {
                return make_bool(truth);
            }
            let computed: Option<i64> = match operator.as_ref() {
                "+" => Some(x.wrapping_add(y)),
                "-" => Some(x.wrapping_sub(y)),
                "*" => Some(x.wrapping_mul(y)),
                _ => None,
            };
            let value = computed?;
            if let TypeConstraint::Integer {
                width, signedness, ..
            } = &binary.ty
            {
                let bits =
                    SemanticConstants::low_bits(value, *width, *signedness != Signedness::Unsigned);
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(bits),
                        written_to_register: false,
                    },
                    ty: binary.ty.clone(),
                    evidence: binary.evidence.clone(),
                }));
            }
            return None;
        }
        None
    }

    fn unsigned_of(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { signedness, .. } => *signedness == Signedness::Unsigned,
            TypeConstraint::Enum { underlying, .. } => {
                matches!(
                    &**underlying,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unsigned,
                        ..
                    }
                )
            }
            _ => false,
        }
    }

    /// 浮点常量的值：float / double，或按类型位宽读的位模式。
    fn try_float(constant: &SemanticExpression) -> Option<f64> {
        let TypeConstraint::Float { width, .. } = &constant.ty else {
            return None;
        };
        let width = *width;
        match &constant.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => Some(*single as f64),
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => Some(*wide),
            SemanticExpressionKind::Constant { value, .. } => {
                let bits = SemanticConstants::try_int64_value(value)?;
                Some(if width == 32 {
                    f32::from_bits(bits as i32 as u32) as f64
                } else {
                    f64::from_bits(bits as u64)
                })
            }
            _ => None,
        }
    }

    /// 整数（或枚举、bool）常量的值，按类型的位宽与符号读。
    #[allow(dead_code)]
    fn try_integer(constant: &SemanticExpression, out: &mut i64) -> bool {
        match Self::try_integer_opt(constant) {
            Some(value) => {
                *out = value;
                true
            }
            None => false,
        }
    }

    fn try_integer_opt(constant: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        if let ConstValue::Bool(flag) = value {
            return Some(if *flag { 1 } else { 0 });
        }
        let (width, signed) = match &constant.ty {
            TypeConstraint::Integer {
                width, signedness, ..
            } => (*width, *signedness != Signedness::Unsigned),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer {
                    width, signedness, ..
                } => (*width, *signedness != Signedness::Unsigned),
                _ => (0, false),
            },
            _ => (0, false),
        };
        if width == 0
            || matches!(
                value,
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Str(_)
            )
        {
            return None;
        }
        let raw = SemanticConstants::try_int64_value(value)?;
        Some(SemanticConstants::low_bits(raw, width, signed))
    }

    fn same_constant(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if let (Some(a), Some(b)) = (Self::try_float(left), Self::try_float(right)) {
            return a == b || (a.is_nan() && b.is_nan());
        }
        if let (Some(x), Some(y)) = (Self::try_integer_opt(left), Self::try_integer_opt(right)) {
            return x == y && std::mem::discriminant(&left.ty) == std::mem::discriminant(&right.ty);
        }
        let (
            SemanticExpressionKind::Constant { value: av, .. },
            SemanticExpressionKind::Constant { value: bv, .. },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        av == bv && std::mem::discriminant(&left.ty) == std::mem::discriminant(&right.ty)
    }

    fn is_redundant_guard(
        statements: &[StructuredStatement],
        index: usize,
        fallthrough: &Fallthrough,
    ) -> bool {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = &statements[index]
        else {
            return false;
        };
        if otherwise.is_some() {
            return false;
        }
        let then_statements = block_items(then);
        if then_statements.len() != 1 {
            return false;
        }
        let StructuredStatement::Semantic {
            statement: early_sem,
            ..
        } = &then_statements[0]
        else {
            return false;
        };
        let SemanticStatementKind::Return { value: early_value } = &early_sem.kind else {
            return false;
        };
        // ¬c 归一成「上界 B ≥ m'」。归一化会剥掉抬宽 / 截断，两次比较须同为有符号、同宽（无符号的 0 < n 与有符号的 n < 1 对负数说的不是一回事）。
        if !is_pure_bound(condition) && !Self::is_pure_comparison(condition) {
            return false;
        }
        let Some(width) = Self::signed_comparison_width(condition) else {
            return false;
        };
        let negated = StructuredStatementFactory::negate(condition);
        let Some((tested, tested_at_least)) = try_as_bound_at_least(&negated) else {
            return false;
        };
        // 守卫一去，这几句在 c 成立时也要执行：只放行既无副作用、也不会多抛异常的值（读字段、取元素、除法都可能抛；守卫读过的 B 再读一次不算）。
        let mut map: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut cursor = index + 1;
        while cursor < statements.len() {
            let StructuredStatement::Semantic { statement: sem, .. } = &statements[cursor] else {
                break;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                break;
            };
            let Some(target_id) = local_id(target) else {
                break;
            };
            let substituted = substitute(value, &map);
            if !Self::is_inert(&substituted, &tested) {
                break;
            }
            map.insert(target_id, substituted);
            cursor += 1;
        }
        if cursor >= statements.len() {
            return false;
        }
        let StructuredStatement::For {
            initializer,
            condition: loop_condition,
            ..
        } = &statements[cursor]
        else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: iterator,
            value: initial,
        } = &initializer.kind
        else {
            return false;
        };
        let Some(iterator_id) = local_id(iterator) else {
            return false;
        };
        let start = substitute(initial, &map);
        if !Self::is_inert(&start, &tested) {
            return false;
        }
        map.insert(iterator_id, start);
        let returned: Option<Arc<SemanticExpression>>;
        if cursor + 2 == statements.len()
            && let StructuredStatement::Semantic { statement: sem, .. } = &statements[cursor + 1]
            && let SemanticStatementKind::Return { value: last } = &sem.kind
        {
            returned = last.as_ref().map(|value| substitute(value, &map));
        } else if cursor + 1 == statements.len() && fallthrough.known {
            returned = fallthrough
                .value
                .as_ref()
                .map(|after| substitute(after, &map));
        } else {
            return false;
        }
        if early_value.is_none() != returned.is_none() {
            return false;
        }
        if let Some(value) = early_value
            && let Some(ret) = &returned
            && !Self::same_returned(value, ret)
        {
            return false;
        }
        // c 成立时首轮不成立：¬c 是 B ≥ m'、首轮是 B ≥ m（同一个上界 B），m' ≤ m 时 B < m' 推出 B < m。
        let first = substitute(loop_condition, &map);
        Self::signed_comparison_width(&first) == Some(width)
            && try_as_bound_at_least(&first).is_some_and(|(bound, at_least)| {
                same_bound(&bound, &tested) && tested_at_least <= at_least
            })
    }

    /// 两次 return 的值相同：结构相同，或都是零值（零值占位 `Default()`、0 / false / null / +0.0 常量）；两边同包着
    /// `abi.return_cast` 时比里面那颗。
    fn same_returned(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: ln,
            arguments: la,
            ..
        } = &left.kind
            && ln.as_ref() == "abi.return_cast"
            && la.len() == 1
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: rn,
                arguments: ra,
                ..
            } = &right.kind
            && rn.as_ref() == "abi.return_cast"
            && ra.len() == 1
        {
            return Self::same_returned(&la[0], &ra[0]);
        }
        StructuralEquality::equal_expression(left, right)
            || (Self::is_zero_value(left) && Self::is_zero_value(right))
    }

    fn is_zero_value(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => name.as_ref() == "Default" && arguments.is_empty(),
            SemanticExpressionKind::Constant {
                value: ConstValue::Null | ConstValue::Bool(false),
                ..
            } => true,
            SemanticExpressionKind::Constant { .. } => {
                if let Some(real) = Self::try_float(value) {
                    return real == 0.0 && !real.is_sign_negative();
                }
                if let Some(whole) = Self::try_integer_opt(value) {
                    return whole == 0;
                }
                false
            }
            _ => false,
        }
    }

    /// 守卫条件是一次上界与常数的比较，上界本身是纯读（字段、Length / Count 读、局部）。
    fn is_pure_comparison(condition: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=")
            && is_pure_bound(left)
            && is_pure_bound(right)
    }

    /// 挪到守卫成立的路上也不会多出副作用或异常的值：常量、局部、形参、守卫已经读过的那个上界（纯读，再读一次抛不出守卫没抛的；
    /// 倒序的 `for (i = list.Count - 1; i >= 0; i--)`），以及它们之间不含除法 / 取余的运算。
    fn is_inert(expression: &SemanticExpression, tested: &SemanticExpression) -> bool {
        if same_bound(expression, tested) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => name.as_ref() == "Default" && arguments.is_empty(),
            SemanticExpressionKind::Unary { operator, operand } => {
                matches!(
                    operator.as_ref(),
                    "-" | "~" | "!" | "cast" | "sign_extend" | "zero_extend" | "truncate"
                ) && Self::is_inert(operand, tested)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%")
                    && Self::is_inert(left, tested)
                    && Self::is_inert(right, tested)
            }
            _ => false,
        }
    }

    /// 有符号整数比较的位宽：非常量的一侧都是不带无符号标记的整数（或枚举）且同宽，常量一侧不看宽度。有符号值的符号扩展按原宽度算
    /// （`0 < sign_extend(n)` 与 `0 < n` 是同一个比较：for 的计数器收窄成 int 之前，条件里的上界还带着这层扩展）。
    fn signed_comparison_width(condition: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Binary { left, right, .. } = &condition.kind else {
            return None;
        };
        let mut width: Option<i32> = None;
        for side in [left.as_ref(), right.as_ref()] {
            if Self::is_unsigned_ty(&side.ty) {
                return None;
            }
            if matches!(side.kind, SemanticExpressionKind::Constant { .. }) {
                continue;
            }
            let compared: &SemanticExpression =
                if let SemanticExpressionKind::Unary { operator, operand } = &side.kind
                    && operator.as_ref() == "sign_extend"
                    && Self::is_signed_integer_ty(&operand.ty)
                {
                    operand
                } else {
                    side
                };
            let held: Option<i32> = match &compared.ty {
                TypeConstraint::Integer { width, .. } => Some(*width),
                TypeConstraint::Enum { underlying, .. } => match &**underlying {
                    TypeConstraint::Integer { width, .. } => Some(*width),
                    _ => None,
                },
                _ => None,
            };
            let Some(held) = held else {
                return None;
            };
            if let Some(seen) = width
                && seen != held
            {
                return None;
            }
            width = Some(held);
        }
        width
    }

    fn is_unsigned_ty(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { signedness, .. } => *signedness == Signedness::Unsigned,
            TypeConstraint::Enum { underlying, .. } => matches!(
                &**underlying,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ),
            _ => false,
        }
    }

    /// C# `Operand.Type: Integer { Signedness: not Unsigned } or Enum { Underlying.Signedness: not Unsigned }`：
    /// 整数或（底层为整数的）枚举、且非无符号才算可剥的符号扩展操作数。
    fn is_signed_integer_ty(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { signedness, .. } => *signedness != Signedness::Unsigned,
            TypeConstraint::Enum { underlying, .. } => matches!(
                &**underlying,
                TypeConstraint::Integer { signedness, .. } if *signedness != Signedness::Unsigned
            ),
            _ => false,
        }
    }

    /// 这条语句执行完接着执行什么的注释见 `Fallthrough`；循环体、switch、try 不传下去（见类型注释）。
    fn nested(
        statement: &StructuredStatement,
        census: &Census,
        fallthrough: &Fallthrough,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, fallthrough, census),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_then = Self::block(then, fallthrough, census);
                let new_otherwise = otherwise
                    .as_ref()
                    .map(|other| Box::new(Self::block(other, fallthrough, census)));
                if new_then == **then && new_otherwise == *otherwise {
                    return statement.clone();
                }
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(new_then),
                    otherwise: new_otherwise,
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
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
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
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
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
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
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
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
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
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
                let mut changed = false;
                let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                for case in cases.iter() {
                    match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => {
                            let new_body = Self::block(body, &Fallthrough::unknown(), census);
                            if new_body != **body {
                                changed = true;
                            }
                            new_cases.push(StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(new_body),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            });
                        }
                        other => new_cases.push(other.clone()),
                    }
                }
                let new_default = Self::block(default, &Fallthrough::unknown(), census);
                if new_default != **default {
                    changed = true;
                }
                if !changed {
                    return statement.clone();
                }
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(new_default),
                    evidence: evidence.clone(),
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
                let new_body = Self::block(body, &Fallthrough::unknown(), census);
                let new_handler = Self::block(handler, &Fallthrough::unknown(), census);
                if new_body == **body && new_handler == **handler {
                    return statement.clone();
                }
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
            _ => statement.clone(),
        }
    }
}
