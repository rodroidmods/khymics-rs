//! Port of `Khymics.Decompiler/Semantics/ValueSlotWebSplitting.cs` (724 lines).
//!
//! 值类型局部的寿命分裂：同一个局部名下互不相干的几段生命期拆成各自的变量。
//! 帧变量恢复把栈槽收成局部；栈着色让几颗寿命不相交、类型相同的临时量共用一个槽。
//! 这里整颗赋值和盖满每个字节的一段访存是强定义；对它的字段写、写进它存储的访存、
//! 按引用 / 当值类型接收者交给调用都是部分定义——同时读它原来的值，不杀别的定义。
//! 按到达定义把同一处读到的定义连成 web，每个 web 改成各自的变量。
//! 不拆：在 lambda 里出现的、地址被拿去做别的（`ptr.add` 之类）的。判据只有数据流事实。
//!
//! NOTE(port): C# 稠密 `BitArray` 用 `Vec<bool>` 代替，判定语义一致、仅性能不同。
//! NOTE(port): C# `SemanticExpressionMap.Map` 对应 `SemanticExpressionMap::map_method`；
//! `RetypeConstantScalarValueSlots` 在内部改名（公开签名不变），并额外回传是否改过，
//! 以对应 C# 的 `ReferenceEquals(scalarRetyped, method)` 判定。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record ValueSlotWebSplittingResult(SemanticMethod Method, int Split)`.
#[derive(Debug)]
pub struct ValueSlotWebSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

pub struct ValueSlotWebSplitting;

#[derive(Clone, Copy)]
struct Definition {
    local: i32,
    block: i32,
    strong: bool,
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let ra = find(parent, a);
    let rb = find(parent, b);
    if ra != rb {
        parent[ra.max(rb)] = ra.min(rb);
    }
}

/// 表达式最底下的接收者（穿过字段链）。
fn root(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &current.kind
    {
        current = receiver.clone();
    }
    current
}

fn root_of_value(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    root(&Arc::new(expression.clone()))
}

impl ValueSlotWebSplitting {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueSlotWebSplittingResult {
        let candidates = Self::candidates(&method);
        if candidates.is_empty() {
            return ValueSlotWebSplittingResult { method, split: 0 };
        }

        let covering_stores = Self::covering_stores(&method, &candidates, lookup);
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let order = SemanticFlow::reverse_post_order(&method, None);
        let predecessors = SemanticFlow::predecessors(&method, true, None);
        let mut definitions: Vec<Definition> = Vec::new();
        let mut at: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for id in &order {
            let statements = &blocks[id].statements;
            for (index, statement) in statements.iter().enumerate() {
                let covered = covering_stores
                    .get(&(*id, index as i32))
                    .copied()
                    .unwrap_or(-1);
                for (local, strong) in Self::defined(statement, &candidates, covered) {
                    at.entry((*id, index as i32))
                        .or_default()
                        .push(definitions.len());
                    definitions.push(Definition {
                        local,
                        block: *id,
                        strong,
                    });
                }
            }
        }

        // 每颗候选在入口处带一个「未定义」伪定义。
        let mut entry_definition: HashMap<i32, usize> = HashMap::new();
        let mut sorted_candidates: Vec<i32> = candidates.iter().copied().collect();
        sorted_candidates.sort_unstable();
        for local in &sorted_candidates {
            entry_definition.insert(*local, definitions.len());
            definitions.push(Definition {
                local: *local,
                block: -1,
                strong: true,
            });
        }

        let total = definitions.len();
        let mut by_local: HashMap<i32, Vec<usize>> = HashMap::new();
        for d in 0..total {
            by_local.entry(definitions[d].local).or_default().push(d);
        }
        let mut in_set: HashMap<i32, Vec<bool>> =
            order.iter().map(|id| (*id, vec![false; total])).collect();
        let mut out_set: HashMap<i32, Vec<bool>> =
            order.iter().map(|id| (*id, vec![false; total])).collect();
        let mut generated: HashMap<i32, Vec<bool>> = HashMap::new();
        for id in &order {
            let mut all = vec![false; total];
            for index in 0..blocks[id].statements.len() {
                if let Some(list) = at.get(&(*id, index as i32)) {
                    for d in list {
                        all[*d] = true;
                    }
                }
            }
            generated.insert(*id, all);
        }

        if let Some(entry) = in_set.get_mut(&method.entry_block_id) {
            for d in entry_definition.values() {
                entry[*d] = true;
            }
        }

        let mut converged = false;
        for _round in 0..64 {
            if converged {
                break;
            }
            converged = true;
            for id in &order {
                let mut incoming = in_set[id].clone();
                if let Some(preds) = predecessors.get(id) {
                    for predecessor in preds {
                        let Some(from_out) = out_set.get(predecessor) else {
                            continue;
                        };
                        // 异常边：落地点看到的是受保护块里任何一处之后的状态。
                        if SemanticReachability::statement_successors(&blocks[predecessor])
                            .contains(id)
                        {
                            for i in 0..total {
                                incoming[i] |= from_out[i];
                            }
                        } else {
                            let pred_in = &in_set[predecessor];
                            let pred_gen = &generated[predecessor];
                            for i in 0..total {
                                incoming[i] |= pred_in[i] | pred_gen[i];
                            }
                        }
                    }
                }

                if incoming != in_set[id] {
                    in_set.insert(*id, incoming);
                    converged = false;
                }

                let mut current = in_set[id].clone();
                for index in 0..blocks[id].statements.len() {
                    let defined = at.get(&(*id, index as i32));
                    Self::step(&mut current, defined, &definitions, &by_local);
                }

                if current != out_set[id] {
                    out_set.insert(*id, current);
                    converged = false;
                }
            }
        }

        if !converged {
            return ValueSlotWebSplittingResult { method, split: 0 };
        }

        let total = definitions.len();
        let mut parent: Vec<usize> = (0..total).collect();

        // 每句里读到的候选：并进到达它的全部定义；同一句里的部分定义也读它，并进同一个 web。读这一侧的 web 记在 readWeb 上。
        let mut read_web: HashMap<(i32, i32, i32), usize> = HashMap::new();
        for id in &order {
            let mut current = in_set[id].clone();
            let statements = &blocks[id].statements;
            for (index, statement) in statements.iter().enumerate() {
                let defined: Vec<usize> = at.get(&(*id, index as i32)).cloned().unwrap_or_default();
                let covered = covering_stores
                    .get(&(*id, index as i32))
                    .copied()
                    .unwrap_or(-1);
                for local in Self::read(statement, &candidates, covered) {
                    let mut reaching: Vec<usize> = by_local[&local]
                        .iter()
                        .copied()
                        .filter(|d| current[*d])
                        .collect();
                    reaching.extend(
                        defined
                            .iter()
                            .copied()
                            .filter(|d| !definitions[*d].strong && definitions[*d].local == local),
                    );
                    if reaching.is_empty() {
                        continue;
                    }

                    for d in reaching[1..].to_vec() {
                        union(&mut parent, reaching[0], d);
                    }

                    read_web.insert((*id, index as i32, local), reaching[0]);
                }

                Self::step(&mut current, Some(&defined), &definitions, &by_local);
            }
        }

        // 分成两个以上 web 的候选才改名：第一个 web 留原编号，其余各起新编号。
        let mut next_local = Self::next_local_id(&method);
        let mut renamed: HashMap<usize, i32> = HashMap::new();
        let mut split = 0i32;
        for local in &candidates {
            let mut roots: Vec<usize> = by_local[local]
                .iter()
                .copied()
                .filter(|d| definitions[*d].block >= 0)
                .map(|d| find(&mut parent, d))
                .collect();
            roots.sort_unstable();
            roots.dedup();
            if roots.len() < 2 {
                continue;
            }

            split += 1;
            let entry_root = find(&mut parent, entry_definition[local]);
            let keep = if roots.contains(&entry_root) {
                entry_root
            } else {
                roots[0]
            };
            for root in roots.iter().copied() {
                if root != keep {
                    renamed.insert(root, next_local);
                    next_local += 1;
                }
            }
        }

        if split == 0 {
            let (scalar_retyped, changed) =
                Self::retype_constant_scalar_value_slots_inner(method, lookup);
            return ValueSlotWebSplittingResult {
                method: scalar_retyped,
                split: if changed { 1 } else { 0 },
            };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let defined: Vec<usize> = at
                    .get(&(block.id, index as i32))
                    .cloned()
                    .unwrap_or_default();
                let next = Self::rename(
                    statement,
                    block.id,
                    index as i32,
                    &defined,
                    &definitions,
                    &renamed,
                    &mut parent,
                    &read_web,
                );
                changed |= next != *statement;
                statements.push(next);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let result = AccessPathFolding::with_blocks(
            &method,
            method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect(),
        );
        let (result, _) = Self::retype_constant_scalar_value_slots_inner(result, lookup);
        ValueSlotWebSplittingResult {
            method: result,
            split,
        }
    }

    /// C# `RetypeConstantScalarValueSlots` 的公开面：包装 inner 并丢弃其
    /// 「是否改过」回传（inner 的 bool 只供 `apply` 对齐 C# 的
    /// `ReferenceEquals(scalarRetyped, method)` 判定）。
    pub fn retype_constant_scalar_value_slots(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        Self::retype_constant_scalar_value_slots_inner(method, lookup).0
    }

    /// Clang 栈着色会让生命周期不相交的 `>8` 字节结构体与标量标志（`bool` / `int`）共用同一帧槽；
    /// 拆成独立 web 后，只装标量整数常量的那份 web 仍沿用结构体的 `ManagedValue` 标注，发射出 `ToPointer(structLocal) != 0`。
    /// 依据 AAPCS64 / ARM64 物理布局不变量：`>8` 字节的值类型不可能由非零整数常量赋值，若某个值类型局部全部定义都是整数常量
    /// （至少一处非零）、且从未被读字段、取址、参与原始访存或作为值类型实参/接收者/返回值使用，则安全降回标量 `bool` / `i32`。
    fn retype_constant_scalar_value_slots_inner(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, bool) {
        let Some(lookup) = lookup else {
            return (method, false);
        };

        let context = method.method.declaring_type.clone();
        let mut value_types: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut constants: HashMap<i32, Vec<i64>> = HashMap::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        let mut used_as_bool: HashSet<i32> = HashSet::new();

        for block in &method.blocks {
            for statement in block.statements.iter() {
                // C# 的 if / else-if 链：四种情形只取第一种命中。
                let mut handled = false;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some(target_id) = local_id(target)
                {
                    handled = true;
                    if let TypeConstraint::ManagedValue { .. } = &target.ty {
                        value_types
                            .entry(target_id)
                            .or_insert_with(|| target.ty.clone());
                    }
                    if let Some(bits) = SemanticConstants::try_int64(value) {
                        constants.entry(target_id).or_default().push(bits);
                    } else {
                        disqualified.insert(target_id);
                    }
                } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Field { .. })
                    && let Some(written_field_root) = local_id(&root(target))
                {
                    handled = true;
                    disqualified.insert(written_field_root);
                } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                    &statement.kind
                {
                    handled = true;
                    for argument in arguments.iter() {
                        for local in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                            .into_iter()
                            .filter_map(|node| local_id(&node))
                        {
                            disqualified.insert(local);
                        }
                    }
                } else if let SemanticStatementKind::Return {
                    value: Some(ret_val),
                } = &statement.kind
                    && matches!(method.return_type, TypeConstraint::ManagedValue { .. })
                {
                    handled = true;
                    for local in SemanticExpressionWalk::all(Some(ret_val))
                        .into_iter()
                        .filter_map(|node| local_id(&node))
                    {
                        disqualified.insert(local);
                    }
                }
                let _ = handled;

                if let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind
                {
                    if let Some(cond_local) = local_id(condition) {
                        used_as_bool.insert(cond_local);
                    } else if let SemanticExpressionKind::Unary { operator, operand } =
                        &condition.kind
                        && operator.as_ref() == "!"
                        && let Some(not_local) = local_id(operand)
                    {
                        used_as_bool.insert(not_local);
                    } else if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &condition.kind
                        && matches!(operator.as_ref(), "==" | "!=")
                        && let Some(eq_local) = local_id(left)
                        && SemanticConstants::try_int64(right) == Some(0)
                    {
                        used_as_bool.insert(eq_local);
                    }
                }

                for expr in SemanticExpressionWalk::all_statement(statement) {
                    match &expr.kind {
                        SemanticExpressionKind::Local { id, .. }
                            if matches!(expr.ty, TypeConstraint::ManagedValue { .. }) =>
                        {
                            value_types.entry(*id).or_insert_with(|| expr.ty.clone());
                        }
                        SemanticExpressionKind::Field {
                            receiver: Some(field_recv),
                            ..
                        } => {
                            if let Some(field_root) = local_id(&root(field_recv)) {
                                disqualified.insert(field_root);
                            }
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(operator.as_ref(), "&" | "ref" | "out") =>
                        {
                            if let Some(addr_local) = local_id(operand) {
                                disqualified.insert(addr_local);
                            }
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if operator.as_ref() == "!" =>
                        {
                            if let Some(neg_local) = local_id(operand) {
                                used_as_bool.insert(neg_local);
                            }
                        }
                        SemanticExpressionKind::Call {
                            receiver,
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            if let Some(recv) = receiver
                                && let Some(recv_id) = local_id(&root(recv))
                            {
                                disqualified.insert(recv_id);
                            }
                            for (i, argument) in arguments.iter().enumerate() {
                                if let Some(arg_id) = local_id(&root_of_value(argument))
                                    && (parameter_types.is_empty()
                                        || i >= parameter_types.len()
                                        || matches!(
                                            parameter_types[i],
                                            TypeConstraint::ManagedValue { .. }
                                                | TypeConstraint::ManagedByRef { .. }
                                        ))
                                {
                                    disqualified.insert(arg_id);
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => {
                            for arg in arguments.iter() {
                                if let Some(arg_id) = local_id(&root_of_value(arg)) {
                                    disqualified.insert(arg_id);
                                }
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            for arg in arguments.iter() {
                                if let Some(arg_id) = local_id(arg) {
                                    disqualified.insert(arg_id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut retypes: HashMap<i32, TypeConstraint> = HashMap::new();
        for (id, mv) in &value_types {
            let TypeConstraint::ManagedValue {
                ty: mv_type,
                evidence: mv_evidence,
            } = mv
            else {
                continue;
            };
            let Some(values) = constants.get(id) else {
                continue;
            };
            if disqualified.contains(id)
                || values.is_empty()
                || !values.iter().any(|v| *v != 0)
                || !lookup
                    .unboxed_instance_size(mv_type, Some(&context))
                    .is_some_and(|size| size > 8)
            {
                continue;
            }

            let is_bool = used_as_bool.contains(id) && values.iter().all(|v| matches!(v, 0 | 1));
            retypes.insert(
                *id,
                if is_bool {
                    TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: mv_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                } else {
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Unknown,
                        evidence: mv_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    }
                },
            );
        }

        if retypes.is_empty() {
            return (method, false);
        }

        let retyped =
            SemanticExpressionMap::map_method(&method, &|expr: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && let Some(scalar_type) = retypes.get(id)
                {
                    let mut node = (*expr).clone();
                    node.ty = scalar_type.clone();
                    return Arc::new(node);
                }
                expr
            });
        (retyped, true)
    }

    /// 值类型、在 lambda 里不出现、不被拿去做地址运算的局部。
    fn candidates(method: &SemanticMethod) -> HashSet<i32> {
        let mut value_locals: HashSet<i32> = HashSet::new();
        let mut excluded: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                // 指向调用方 ref/out 形参存储的指针别名局部不是独立帧槽，绝不能切开。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some(alias_id) = local_id(target)
                    && matches!(value.kind, SemanticExpressionKind::Parameter { .. })
                    && ByRefParameterAccessFolding::is_by_ref(value)
                {
                    excluded.insert(alias_id);
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::Local { id, .. }
                            if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) =>
                        {
                            value_locals.insert(*id);
                        }
                        SemanticExpressionKind::Lambda { .. } => {
                            for node in SemanticExpressionWalk::all(Some(&expression)) {
                                if let Some(captured) = local_id(&node) {
                                    excluded.insert(captured);
                                }
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if matches!(
                            name.as_ref(),
                            "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
                        ) =>
                        {
                            for operand in arguments.iter() {
                                if let Some(id) = local_id(operand) {
                                    excluded.insert(id);
                                }
                            }
                        }
                        SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } if matches!(operator.as_ref(), "+" | "-") => {
                            for operand in [left.as_ref(), right.as_ref()] {
                                if let Some(id) = local_id(operand) {
                                    excluded.insert(id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        for id in &excluded {
            value_locals.remove(id);
        }
        value_locals
    }

    /// 一段访存把这颗值的每个字节都重写了，中间没人读它（`str d0, [sp]; str s1, [sp, #8]` 按 lane 拆开之后是三次 4 字节的写）：
    /// 和整颗赋值一样是新的一颗值，这一段的第一句就是强定义。返回（块、句）→ 局部。量不出类型大小的不算。
    fn covering_stores(
        method: &SemanticMethod,
        candidates: &HashSet<i32>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashMap<(i32, i32), i32> {
        let mut result: HashMap<(i32, i32), i32> = HashMap::new();
        let Some(lookup) = lookup else {
            return result;
        };

        for block in &method.blocks {
            let mut runs: HashMap<i32, (usize, Vec<(i64, i64)>)> = HashMap::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let written = Self::written_range(statement, candidates);
                let mentioned: Vec<Arc<SemanticExpression>> =
                    SemanticExpressionWalk::all_statement(statement)
                        .into_iter()
                        .filter(|node| local_id(node).is_some_and(|id| candidates.contains(&id)))
                        .collect();
                let mut distinct_ids: Vec<i32> = Vec::new();
                for node in &mentioned {
                    if let Some(id) = local_id(node)
                        && !distinct_ids.contains(&id)
                    {
                        distinct_ids.push(id);
                    }
                }
                for local in distinct_ids {
                    let first_mentioned = mentioned
                        .iter()
                        .find(|node| local_id(node) == Some(local))
                        .unwrap();
                    let range = written.filter(|range| range.0 == local);
                    let mentioned_count = mentioned
                        .iter()
                        .filter(|node| local_id(node) == Some(local))
                        .count();
                    let (size, range_ok) = match (&first_mentioned.ty, &range) {
                        (TypeConstraint::ManagedValue { ty, .. }, Some(range))
                            if mentioned_count == 1 =>
                        {
                            (lookup.unboxed_instance_size(ty, None), Some(*range))
                        }
                        _ => (None, None),
                    };
                    let Some(range) = range_ok else {
                        runs.remove(&local);
                        continue;
                    };
                    let Some(size) = size else {
                        runs.remove(&local);
                        continue;
                    };

                    let run = runs.entry(local).or_insert_with(|| (index, Vec::new()));
                    run.1.push((range.1, range.2));
                    let covers = Self::covers_ranges(&run.1, size);
                    let first = run.0;
                    if covers {
                        result.insert((block.id, first as i32), local);
                        runs.remove(&local);
                    }
                }
            }
        }

        result
    }

    fn written_range(
        statement: &SemanticStatement,
        candidates: &HashSet<i32>,
    ) -> Option<(i32, i64, i64)> {
        // 搬 / 填内存的库函数（memcpy / memmove / memset）：目的起的 n 个字节整段被重写，不读目的原来的内容。
        // 目的正好是这颗局部的存储、n 是常数时就是写它的 [0, n)——盖满整颗就和整颗赋值一样是新的一颗值
        // （按值传大结构体前的调用方拷贝：`memcpy(&临时量, &源, sizeof)`，同一格先后借给两次拷贝时各是各的值）。
        let routine: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) =>
            {
                Some(value.clone())
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && local_id(target).is_some_and(|id| !candidates.contains(&id)) =>
            {
                Some(value.clone())
            }
            _ => None,
        };
        if let Some(routine) = routine
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &routine.kind
            && matches!(
                name.as_ref(),
                "call.memcpy"
                    | "call.memmove"
                    | "call.memset"
                    | "call.__memcpy_chk"
                    | "call.__memmove_chk"
                    | "call.__memset_chk"
            )
            && arguments.len() >= 3
            && let Some(destination) = local_id(&arguments[0])
            && candidates.contains(&destination)
            && let Some(bytes) = SemanticConstants::try_int64(&arguments[2])
            && bytes > 0
        {
            return Some((destination, 0, bytes));
        }

        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            return None;
        }

        let target_and: Option<(i32, i32, i64)> = if arguments.len() == 2 {
            local_id(&arguments[1]).map(|id| (id, 1, 0))
        } else if arguments.len() == 3 {
            if let Some(id) = local_id(&arguments[1])
                && let Some(known) = SemanticConstants::try_int64(&arguments[2])
            {
                Some((id, 1, known))
            } else if let Some(id) = local_id(&arguments[2]) {
                Some((id, 2, 0))
            } else {
                None
            }
        } else if arguments.len() == 4 {
            if let Some(id) = local_id(&arguments[2])
                && let Some(known) = SemanticConstants::try_int64(&arguments[3])
            {
                Some((id, 2, known))
            } else {
                None
            }
        } else {
            None
        };
        let (target_id, values, offset) = target_and?;
        if !candidates.contains(&target_id) {
            return None;
        }

        let width: i64 = if *access_width > 0 {
            *access_width as i64
        } else if values == 1 {
            match &arguments[0].ty {
                TypeConstraint::Float { width: 32, .. } => 4,
                TypeConstraint::Float { width: 64, .. } => 8,
                _ => 0,
            }
        } else {
            0
        };
        if width > 0 {
            Some((target_id, offset, offset + width))
        } else {
            None
        }
    }

    fn covers_ranges(written: &[(i64, i64)], size: i32) -> bool {
        let mut sorted: Vec<(i64, i64)> = written.to_vec();
        sorted.sort_by_key(|range| range.0);
        let mut reached = 0i64;
        for (start, end) in sorted {
            if start > reached {
                return false;
            }
            reached = reached.max(end);
        }
        size > 0 && reached >= size as i64
    }

    /// 一句里对候选的定义：整颗赋值、盖满整颗的那段访存的第一句是强定义；字段写、写进存储的访存、按引用 / 当值类型接收者交给调用是部分定义。
    fn defined(
        statement: &SemanticStatement,
        candidates: &HashSet<i32>,
        covered: i32,
    ) -> Vec<(i32, bool)> {
        let mut seen: Vec<(i32, bool)> = Vec::new();
        let add = |seen: &mut Vec<(i32, bool)>, item: (i32, bool)| {
            if !seen.contains(&item) {
                seen.push(item);
            }
        };

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(whole) = local_id(target)
            && candidates.contains(&whole)
        {
            add(&mut seen, (whole, true));
        }

        if covered >= 0 {
            add(&mut seen, (covered, true));
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && let Some(root_id) = local_id(&root(target))
            && candidates.contains(&root_id)
        {
            add(&mut seen, (root_id, false));
        }

        if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            for argument in arguments.iter() {
                if let Some(id) = local_id(&root_of_value(argument))
                    && candidates.contains(&id)
                {
                    add(&mut seen, (id, false));
                }
            }
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && let Some(receiver_id) = local_id(&root(receiver))
                        && candidates.contains(&receiver_id)
                    {
                        add(&mut seen, (receiver_id, false));
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        if let Some(argument_id) = local_id(&root_of_value(argument))
                            && candidates.contains(&argument_id)
                            && (parameter_types.is_empty()
                                || index >= parameter_types.len()
                                || matches!(
                                    parameter_types[index],
                                    TypeConstraint::ManagedByRef { .. }
                                ))
                        {
                            add(&mut seen, (argument_id, false));
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("call.") => {
                    for argument in arguments.iter() {
                        if let Some(id) = local_id(&root_of_value(argument))
                            && candidates.contains(&id)
                        {
                            add(&mut seen, (id, false));
                        }
                    }
                }
                _ => {}
            }
        }

        // 同一句里既整颗赋值又部分写同一颗：按整颗算。
        let strong_ids: HashSet<i32> = seen
            .iter()
            .filter(|item| item.1)
            .map(|item| item.0)
            .collect();
        seen.into_iter()
            .filter(|item| item.1 || !strong_ids.contains(&item.0))
            .collect()
    }

    /// 一句里读到的候选（整颗赋值的目标本身不算读；其余出现都算，部分写也读原来的值）。
    fn read(statement: &SemanticStatement, candidates: &HashSet<i32>, covered: i32) -> Vec<i32> {
        let target: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(target.clone())
            }
            _ => None,
        };
        let mut result: Vec<i32> = Vec::new();
        let mut seen: IndexSet<i32> = IndexSet::new();
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let Some(id) = local_id(&node) {
                let is_target = target.as_ref().is_some_and(|t| Arc::ptr_eq(t, &node));
                if !is_target && id != covered && candidates.contains(&id) && seen.insert(id) {
                    result.push(id);
                }
            }
        }
        result
    }

    fn step(
        current: &mut [bool],
        defined: Option<&Vec<usize>>,
        definitions: &[Definition],
        by_local: &HashMap<i32, Vec<usize>>,
    ) {
        let Some(defined) = defined else {
            return;
        };

        for d in defined {
            if definitions[*d].strong {
                for other in &by_local[&definitions[*d].local] {
                    current[*other] = false;
                }
            }
        }

        for d in defined {
            current[*d] = true;
        }
    }

    /// 改名：整颗赋值的目标按它自己那条定义的 web；其余出现按这一句读到的 web。
    #[allow(clippy::too_many_arguments)]
    fn rename(
        statement: &SemanticStatement,
        block_id: i32,
        index: i32,
        defined: &[usize],
        definitions: &[Definition],
        renamed: &HashMap<usize, i32>,
        parent: &mut Vec<usize>,
        read_web: &HashMap<(i32, i32, i32), usize>,
    ) -> SemanticStatement {
        let whole_target: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(target.clone())
            }
            _ => None,
        };
        let whole_id = whole_target.as_ref().and_then(|t| local_id(t));

        // `readName` 依赖并查集（路径压缩会改状态），而 Rewrite 闭包只要求 Fn：
        // 先按本句出现过的局部号算好改名表，闭包只查表。
        fn read_name(
            local: i32,
            block_id: i32,
            index: i32,
            defined: &[usize],
            definitions: &[Definition],
            renamed: &HashMap<usize, i32>,
            parent: &mut Vec<usize>,
            read_web: &HashMap<(i32, i32, i32), usize>,
        ) -> i32 {
            let web = read_web
                .get(&(block_id, index, local))
                .copied()
                .or_else(|| {
                    defined
                        .iter()
                        .copied()
                        .find(|d| definitions[*d].local == local)
                });
            match web {
                Some(web) => renamed.get(&find(parent, web)).copied().unwrap_or(local),
                None => local,
            }
        }

        let target_name = match whole_id {
            None => -1,
            Some(whole) => defined
                .iter()
                .copied()
                .filter(|d| definitions[*d].local == whole && definitions[*d].strong)
                .map(|d| renamed.get(&find(parent, d)).copied().unwrap_or(whole))
                .next()
                .unwrap_or(whole),
        };

        let mut read_names: HashMap<i32, i32> = HashMap::new();
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let Some(id) = local_id(&node)
                && !read_names.contains_key(&id)
            {
                let name = read_name(
                    id,
                    block_id,
                    index,
                    defined,
                    definitions,
                    renamed,
                    parent,
                    read_web,
                );
                read_names.insert(id, name);
            }
        }

        let whole_target_ref = &whole_target;
        let mapped = SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    let is_whole_target = whole_target_ref
                        .as_ref()
                        .is_some_and(|t| Arc::ptr_eq(t, &expression));
                    if !is_whole_target
                        && let Some(&name) = read_names.get(id)
                        && name != *id
                    {
                        let mut node = (*expression).clone();
                        if let SemanticExpressionKind::Local { id: node_id, .. } = &mut node.kind {
                            *node_id = name;
                        }
                        return Arc::new(node);
                    }
                }
                expression
            },
            false,
        );

        match (whole_target, whole_id) {
            (Some(target_arc), Some(whole))
                if target_name != whole
                    && matches!(mapped.kind, SemanticStatementKind::Assign { .. }) =>
            {
                let SemanticStatementKind::Assign { value, .. } = &mapped.kind else {
                    unreachable!()
                };
                let mut new_target = (*target_arc).clone();
                if let SemanticExpressionKind::Local { id, .. } = &mut new_target.kind {
                    *id = target_name;
                }
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(new_target),
                        value: value.clone(),
                    },
                    evidence: mapped.evidence.clone(),
                }
            }
            _ => mapped,
        }
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0i32;
        let mut seen = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let Some(id) = local_id(&node) {
                        if !seen || id > max {
                            max = id;
                        }
                        seen = true;
                    }
                }
            }
        }
        if seen { max + 1 } else { 1 }
    }
}
