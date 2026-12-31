//! Port of `Khymics.Decompiler/Semantics/EdgeEqualityCopyFolding.cs`.
//!
//! 条件边上已知等于常量的那颗值，拷进汇合局部时写回常量。
//!
//! AArch64 后端的冗余拷贝消除（RedundantCopyElimination）：`cbz w0, L` / `cmp w0, #c; b.eq L` 之后，L 的唯一前驱就是这次判定，
//! L 里把同一个寄存器再设成 0 / c 的 `mov` 多余，被删掉，值直接留在原寄存器里流进汇合。提升出来就是汇合局部在这条边上
//! 「拷贝被测的那颗值」：`if (num == 0) { num2 = num; } else { num2 = … ? 2 : 1; } return (PackRewardState)num2;`。
//! 中端 GVN 早已按等式把这条边上的 num 换成了常量，源码这里就是 c（`return PackRewardState.locked;`）；汇合值的各处定义
//! 都是常量，枚举定型、返回拆分才认得出来。
//!
//! 只改汇合局部（至少两处定义）的裸拷贝 `y = r`，r 在拷贝处必等于常量 c：沿 CFG 前向传播「r == c」，条件分支的
//! `r == c` 真边、`r != c` 假边上加上这条事实，写 r 的赋值杀掉它，汇合处取各入边的交集（几条路都已知 r == c 才算——
//! GoogleLanguages.GetPluralType 里两处「返回 Zero」被合成一块，都靠 `n` 本身就是 0 省掉了 mov）。值换成按 r 定型的常量 c。
//! r 可以是局部，也可以是形参；取过地址的不跟踪。跳转表的后继按登记表算，算不出就整方法不动。
//!
//! SSA 层的 `Analysis.EdgeZeroPhiInputPass` 做的是同一件事，但那里没有类型：`cbz w0`
//! 只证明低 32 位是 0，调用写出的 x0、按 64 位用的 φ 都盖不住，只能放弃。到这里 r 与 y 已按元数据定了宽度：两边是同宽的整数（或枚举）时，
//! 测的位就是拷的位。判据只用 CFG、相等关系与位宽，不绑类型名、方法名或 Unity 版本。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::loop_counter_sinking::{const_int64, try_int64};
use super::straight_line_merge::{keep_reachable, statement_successors};

#[derive(Clone, Debug)]
pub struct EdgeEqualityCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// (is_parameter, id)
type FactKey = (bool, i32);
type Facts = IndexMap<FactKey, SemanticExpression>;

pub struct EdgeEqualityCopyFolding;

impl EdgeEqualityCopyFolding {
    pub fn apply(
        method: SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> EdgeEqualityCopyFoldingResult {
        let mut definitions: HashMap<i32, i32> = HashMap::new();
        let mut escaped: HashSet<FactKey> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    *definitions.entry(*id).or_insert(0) += 1;
                }
            }
            Self::collect_escaped(statement, &mut escaped);
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let ids: HashSet<i32> = blocks.keys().copied().collect();
        let mut successors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let Some(jumps) = jump_targets(block, jump_tables, &ids) else {
                return EdgeEqualityCopyFoldingResult { method, folded: 0 };
            };
            let mut targets = statement_successors(block);
            // C# 这里用的是 `SemanticReachability.Successors(block)`（含异常边）再拼跳转表；
            // 语句后继由 statement_successors 给出，异常边补在后面，与 C# 等价。
            targets.extend(block.exception_successors.iter().copied());
            targets.extend(jumps.iter().copied());
            {
                let mut seen: HashSet<i32> = HashSet::new();
                targets.retain(|target| seen.insert(*target));
            }
            successors.insert(block.id, targets);
        }

        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for (&id, targets) in &successors {
            for &target in targets {
                predecessors.entry(target).or_default().push(id);
            }
        }

        // 各块入口的事实：null 是「还没有路到过」（最乐观），入口块是空集；只会越变越少，迭代到不动点。
        let mut entries: HashMap<i32, Facts> = HashMap::new();
        entries.insert(method.entry_block_id, Facts::new());
        let mut pending: VecDeque<i32> = method.blocks.iter().map(|block| block.id).collect();
        let mut queued: HashSet<i32> = pending.iter().copied().collect();
        while let Some(id) = pending.pop_front() {
            queued.remove(&id);
            let mut merged: Option<Facts> = if id == method.entry_block_id {
                Some(Facts::new())
            } else {
                None
            };
            if let Some(sources) = predecessors.get(&id) {
                for &from in sources {
                    let Some(known) = entries.get(&from) else {
                        continue;
                    };
                    let mut scratch: Vec<(usize, SemanticStatement)> = Vec::new();
                    let transferred = Self::transfer(
                        known,
                        &blocks[&from].statements,
                        &escaped,
                        None,
                        None,
                        &mut scratch,
                    );
                    let edge = Self::refine(transferred, &blocks[&from], id, &escaped);
                    merged = Some(match merged {
                        None => edge,
                        Some(previous) => Self::meet(&previous, &edge),
                    });
                }
            }

            let Some(merged_facts) = merged else {
                continue;
            };
            if entries
                .get(&id)
                .is_some_and(|previous| Self::same(previous, &merged_facts))
            {
                continue;
            }

            entries.insert(id, merged_facts);
            if let Some(nexts) = successors.get(&id) {
                for &next in nexts {
                    if queued.insert(next) {
                        pending.push_back(next);
                    }
                }
            }
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let Some(facts) = entries.get(&block.id).filter(|facts| !facts.is_empty()) else {
                continue;
            };
            let mut replaced: Vec<(usize, SemanticStatement)> = Vec::new();
            Self::transfer(
                facts,
                &block.statements,
                &escaped,
                Some(&definitions),
                Some(&method.return_type),
                &mut replaced,
            );
            if !replaced.is_empty() {
                let mut statements = block.statements.to_vec();
                for (index, value) in &replaced {
                    statements[*index] = value.clone();
                }
                folded += replaced.len() as i32;
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            EdgeEqualityCopyFoldingResult { method, folded: 0 }
        } else {
            EdgeEqualityCopyFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn collect_escaped(statement: &SemanticStatement, escaped: &mut HashSet<FactKey>) {
        for node in SemanticExpressionWalk::all_statement(statement) {
            match &node.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                {
                    if let Some(key) = Self::key(operand) {
                        escaped.insert(key);
                    }
                }
                SemanticExpressionKind::AddressOf { target } => {
                    if let Some(key) = Self::key(target) {
                        escaped.insert(key);
                    }
                }
                SemanticExpressionKind::Call {
                    structure_return,
                    parameter_types,
                    arguments,
                    ..
                } => {
                    if let Some(sret) = structure_return {
                        if let Some(key) = Self::key(sret) {
                            escaped.insert(key);
                        }
                    }
                    for i in 0..usize::min(arguments.len(), parameter_types.len()) {
                        if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. }) {
                            if let Some(key) = Self::key(&arguments[i]) {
                                escaped.insert(key);
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    parameter_types,
                    arguments,
                    ..
                } => {
                    for i in 0..usize::min(arguments.len(), parameter_types.len()) {
                        if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. }) {
                            if let Some(key) = Self::key(&arguments[i]) {
                                escaped.insert(key);
                            }
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    structure_return: Some(sret),
                    ..
                } => {
                    if let Some(key) = Self::key(sret) {
                        escaped.insert(key);
                    }
                }
                SemanticExpressionKind::Lambda { .. } => {
                    for inner in node.body_statements() {
                        if let SemanticStatementKind::Assign { target, .. } = &inner.kind {
                            if let Some(key) = Self::key(target) {
                                escaped.insert(key);
                            }
                        }
                        Self::collect_escaped(inner, escaped);
                    }
                }
                _ => {}
            }
        }
    }

    /// 走过一串语句之后的事实：写 r 的赋值杀掉 r。给了 definitions 时顺带记下要换的拷贝
    /// （汇合局部、同宽、r 此刻必等于常量）。
    fn transfer(
        facts: &Facts,
        statements: &[SemanticStatement],
        _escaped: &HashSet<FactKey>,
        definitions: Option<&HashMap<i32, i32>>,
        return_type: Option<&TypeConstraint>,
        replaced: &mut Vec<(usize, SemanticStatement)>,
    ) -> Facts {
        let mut current: Facts = facts.clone();
        for (index, statement) in statements.iter().enumerate() {
            // 同一个后端优化落在返回上：`cbz x0, L; … L: ret`，x0 已是 0，`mov x0, #0` 被删掉，返回整数的方法直接把测过的空引用当 0 返回
            if let Some(return_ty) = return_type.filter(|_| definitions.is_some()) {
                if let SemanticStatementKind::Return {
                    value: Some(returned),
                } = &statement.kind
                {
                    if matches!(
                        return_ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    ) {
                        let bare = match &returned.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                                Some(&arguments[0])
                            }
                            _ => Some(returned.as_ref()),
                        };
                        if let Some(bare_expr) = bare {
                            if matches!(
                                bare_expr.ty,
                                TypeConstraint::ManagedReference { .. }
                                    | TypeConstraint::NativePointer { .. }
                            ) {
                                if let Some(tested) = Self::key(bare_expr) {
                                    if let Some(zero) = current.get(&tested) {
                                        let zero_bits = match &zero.kind {
                                            SemanticExpressionKind::Constant { value, .. } => {
                                                const_int64(value)
                                                    .map(|bits| bits == 0)
                                                    .or(Some(matches!(value, ConstValue::Null)))
                                            }
                                            _ => None,
                                        };
                                        if zero_bits == Some(true) {
                                            let value_ty = return_ty.clone();
                                            let constant = SemanticExpression {
                                                kind: SemanticExpressionKind::Constant {
                                                    value: if matches!(
                                                        return_ty,
                                                        TypeConstraint::Integer { width: 1, .. }
                                                    ) {
                                                        ConstValue::Bool(false)
                                                    } else {
                                                        ConstValue::I64(0)
                                                    },
                                                    written_to_register: false,
                                                },
                                                ty: value_ty,
                                                evidence: statement.evidence.clone(),
                                            };
                                            replaced.push((
                                                index,
                                                SemanticStatement {
                                                    kind: SemanticStatementKind::Return {
                                                        value: Some(Arc::new(constant)),
                                                    },
                                                    evidence: statement.evidence.clone(),
                                                },
                                            ));
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };

            if let Some(defs) = definitions {
                if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                    if let Some(source) = Self::key(value) {
                        if let Some(constant) = current.get(&source) {
                            if defs.get(target_id).copied().unwrap_or(0) >= 2 {
                                if let Some(held) = Self::width(&target.ty) {
                                    if Some(held) == Self::width(&value.ty) {
                                        let mut constant = constant.clone();
                                        constant.ty = value.ty.clone();
                                        replaced.push((
                                            index,
                                            SemanticStatement {
                                                kind: SemanticStatementKind::Assign {
                                                    target: target.clone(),
                                                    value: Arc::new(constant),
                                                },
                                                evidence: statement.evidence.clone(),
                                            },
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some(written) = Self::key(target) {
                current.shift_remove(&written);
            }
        }
        current
    }

    /// 沿 from 末尾的条件分支走到 to：`r == c` 的真边、`r != c` 的假边上加上 r == c。
    fn refine(facts: Facts, from: &SemanticBlock, to: i32, escaped: &HashSet<FactKey>) -> Facts {
        let Some((tested, constant)) = Self::equality_on_edge(from, to) else {
            return facts;
        };
        let Some(key) = Self::key(&tested) else {
            return facts;
        };
        if escaped.contains(&key) {
            return facts;
        }
        let mut refined = facts;
        refined.insert(key, constant);
        refined
    }

    fn meet(left: &Facts, right: &Facts) -> Facts {
        let mut met = Facts::new();
        for (key, constant) in left {
            if let Some(other) = right.get(key) {
                if Self::equal(constant, other) {
                    met.insert(*key, constant.clone());
                }
            }
        }
        met
    }

    fn same(left: &Facts, right: &Facts) -> bool {
        left.len() == right.len()
            && left.iter().all(|(key, value)| {
                right
                    .get(key)
                    .is_some_and(|other| Self::equal(value, other))
            })
    }

    fn equal(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        matches!(
            (try_int64(left), try_int64(right)),
            (Some(a), Some(b)) if a == b
        )
    }

    /// 引用也跟踪（只会配上与 null 的比较，见 `is_integer`）：返回整数的方法在空分支里把它当 0 返回。
    fn key(expression: &SemanticExpression) -> Option<FactKey> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. }
                if Self::width(&expression.ty).is_some() || Self::is_reference(&expression.ty) =>
            {
                Some((false, *id))
            }
            SemanticExpressionKind::Parameter { index, .. }
                if Self::width(&expression.ty).is_some() || Self::is_reference(&expression.ty) =>
            {
                Some((true, *index))
            }
            _ => None,
        }
    }

    fn is_reference(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        )
    }

    /// 走 from 末尾的条件分支到 to 时成立的 `r == c`：r 是局部或形参、c 是整数常量，
    /// 两条边指向同一块时什么也定不下。
    fn equality_on_edge(
        from: &SemanticBlock,
        to: i32,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let last = from.statements.last()?;
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") || true_block == false_block {
            return None;
        }
        let edge_block = if operator.as_ref() == "==" {
            *true_block
        } else {
            *false_block
        };
        if edge_block != to {
            return None;
        }

        let is_local_or_param = |expr: &SemanticExpression| {
            matches!(
                expr.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        };
        let is_constant = |expr: &SemanticExpression| {
            matches!(expr.kind, SemanticExpressionKind::Constant { .. })
        };
        if is_local_or_param(left) && is_constant(right) && Self::is_integer(left, right) {
            Some(((**left).clone(), (**right).clone()))
        } else if is_constant(left) && is_local_or_param(right) && Self::is_integer(right, left) {
            Some(((**right).clone(), (**left).clone()))
        } else {
            None
        }
    }

    fn is_integer(tested: &SemanticExpression, constant: &SemanticExpression) -> bool {
        if Self::width(&tested.ty).is_some() {
            try_int64(constant).is_some()
        } else if Self::is_reference(&tested.ty) {
            match &constant.kind {
                SemanticExpressionKind::Constant { value, .. } => {
                    matches!(value, ConstValue::Null) || matches!(const_int64(value), Some(0))
                }
                _ => false,
            }
        } else {
            false
        }
    }

    fn width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } => Some(*width),
            TypeConstraint::Enum { underlying, .. } => Self::width(underlying),
            _ => None,
        }
    }
}

/// NOTE(port): `SemanticJumpTables.Targets`（Wave 0 foundation）内联版。
fn jump_targets(
    block: &SemanticBlock,
    registry: Option<&JumpTableRegistry>,
    blocks: &HashSet<i32>,
) -> Option<Vec<i32>> {
    let last = block.statements.last()?;
    let SemanticStatementKind::IndirectBranch { .. } = &last.kind else {
        return Some(Vec::new());
    };
    let registry = registry?;
    let mut found: Option<Vec<i32>> = None;
    for item in last.evidence.items() {
        let Some(address) = item.address_start else {
            continue;
        };
        let Some(table) = registry.try_get(address) else {
            continue;
        };
        let mut targets: Vec<i32> = table.cases.iter().map(|(_, target)| target.0).collect();
        if table.sparse_label.is_some() {
            targets.push(table.default.0);
        }
        targets.dedup();
        match &found {
            None => found = Some(targets),
            Some(previous) if previous == &targets => {}
            Some(_) => return None,
        }
    }
    let found = found?;
    found
        .iter()
        .all(|target| blocks.contains(target))
        .then_some(found)
}
