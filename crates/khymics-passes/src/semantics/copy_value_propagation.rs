//! Port of `Khymics.Decompiler/Semantics/CopyValuePropagation.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::dead_local_elimination::DeadLocalElimination;
use super::semantic_reachability::SemanticReachability;

const ABSENT: i32 = 0;
const UNKNOWN: i32 = -1;

/// 按值的来历做的全局抄写传播：互抄成网的局部在使用点换回此刻还装着同一个值的那颗根。
pub struct CopyValuePropagation;

impl CopyValuePropagation {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let Some(analysis) = Analysis::build(&method) else {
            return method;
        };
        let mut replaced = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let Some(entry) = analysis.in_states.get(&block.id) else {
                continue;
            };
            let mut state = entry.clone();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let next = analysis.rewrite_reads(statement, &state, &mut replaced);
                analysis.transfer(statement, &mut state, block.id, index);
                if !std::ptr::eq(&next, statement) {
                    changed = true;
                    if let SemanticStatementKind::Assign { target, value } = &next.kind
                        && matches!((&target.kind, &value.kind),
                            (SemanticExpressionKind::Local { id: a, .. }, SemanticExpressionKind::Local { id: b, .. }) if a == b)
                    {
                        continue;
                    }
                }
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
        if crate::cached_env!("IL2CPP_TRACE_COPYWEBS") == Some("1") {
            eprintln!(
                "[copywebs] {} replaced={replaced}",
                method.method.declaring_type.full_name()
            );
        }
        if replaced == 0 {
            return method;
        }
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.copy_metadata_from(&method, false);
        for block in &method.blocks {
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        result.entry_block_id = method.entry_block_id;
        result.diagnostics.extend_from(&method.diagnostics);
        DeadLocalElimination::apply(result)
    }

    /// `target = source` 是原样抄写：两边同型，或者同一个域、同宽。
    pub fn is_identity_copy(target: &SemanticExpression, source: &SemanticExpression) -> bool {
        if same_shape(&target.ty, &source.ty) {
            return true;
        }
        if matches!(
            &target.ty,
            TypeConstraint::ManagedReference { ty: Some(_), .. }
        ) && matches!(
            &source.ty,
            TypeConstraint::ManagedReference { ty: Some(_), .. }
        ) {
            return false;
        }
        matches!((view(target), view(source)), (Some(a), Some(b)) if a == b)
    }
}

fn same_shape(a: &TypeConstraint, b: &TypeConstraint) -> bool {
    // `TypeConstraintShape.Same`：形状相同（证据不算）。
    match (a, b) {
        (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
        (
            TypeConstraint::Integer {
                width: wa,
                signedness: sa,
                ..
            },
            TypeConstraint::Integer {
                width: wb,
                signedness: sb,
                ..
            },
        ) => wa == wb && sa == sb,
        (TypeConstraint::Float { width: wa, .. }, TypeConstraint::Float { width: wb, .. }) => {
            wa == wb
        }
        (
            TypeConstraint::ManagedReference { ty: ta, .. },
            TypeConstraint::ManagedReference { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::ManagedValue { ty: ta, .. },
            TypeConstraint::ManagedValue { ty: tb, .. },
        ) => ta == tb,
        (TypeConstraint::NativePointer { .. }, TypeConstraint::NativePointer { .. }) => true,
        _ => false,
    }
}

/// 值落在哪一域、多宽。ManagedByRef 不能当作 64 位整数值视图。
fn view(expression: &SemanticExpression) -> Option<(bool, i32)> {
    match &expression.ty {
        TypeConstraint::Integer { width, .. } => Some((false, *width)),
        TypeConstraint::Enum { underlying, .. } => match &**underlying {
            TypeConstraint::Integer { width, .. } => Some((false, *width)),
            _ => None,
        },
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
            Some((false, 64))
        }
        TypeConstraint::Float { width, .. } => Some((true, *width)),
        TypeConstraint::Unknown { .. } => match &expression.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => register_view(name),
            _ => None,
        },
        _ => None,
    }
}

fn register_view(name: &str) -> Option<(bool, i32)> {
    if name.len() < 2 || !name[1..].chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    match name.chars().next()? {
        'x' => Some((false, 64)),
        'w' => Some((false, 32)),
        'd' => Some((true, 64)),
        's' => Some((true, 32)),
        _ => None,
    }
}

/// 局部与形参共用的槽：局部按编号，形参按 `-(下标 + 2)`。
fn key_of(expression: &SemanticExpression) -> i64 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id as i64,
        SemanticExpressionKind::Parameter { index, .. } => -(*index as i64 + 2),
        _ => i64::MIN,
    }
}

struct Analysis {
    slots: IndexMap<i64, usize>,
    representatives: Vec<Arc<SemanticExpression>>,
    classes: Vec<Vec<usize>>,
    class_of: Vec<usize>,
    definitions: IndexMap<(i32, usize), i32>,
    origins: Vec<usize>,
    invariant: Vec<bool>,
    entry_values: Vec<i32>,
    in_states: IndexMap<i32, Vec<i32>>,
}

impl Analysis {
    fn new_value(&mut self, slot: usize, invariant: bool) -> i32 {
        self.origins.push(slot);
        self.invariant.push(invariant);
        (self.origins.len() - 1) as i32
    }

    fn build(method: &SemanticMethod) -> Option<Analysis> {
        let mut excluded: HashSet<i64> = HashSet::new();
        let mut assigned_parameters: HashSet<i32> = HashSet::new();
        let mut assign_counts: IndexMap<i64, i32> = IndexMap::new();
        let mut representatives: IndexMap<i64, Arc<SemanticExpression>> = IndexMap::new();
        let mut copies: Vec<(i64, i64)> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. } => {
                            let key = key_of(&expression);
                            representatives
                                .entry(key)
                                .or_insert_with(|| expression.clone());
                            // 值类型是一块存储；按引用形参与 <0 的局部也排除。
                            let negative_local = matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id < 0);
                            if matches!(
                                expression.ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::Conflict { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            ) || negative_local
                            {
                                excluded.insert(key);
                            }
                        }
                        SemanticExpressionKind::AddressOf { target }
                            if matches!(
                                target.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) =>
                        {
                            excluded.insert(key_of(target));
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr")
                                && matches!(
                                    operand.kind,
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                ) =>
                        {
                            excluded.insert(key_of(operand));
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            for (index, argument) in arguments.iter().enumerate() {
                                if matches!(
                                    argument.kind,
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                ) && matches!(
                                    parameter_types.get(index),
                                    Some(TypeConstraint::ManagedByRef { .. })
                                ) {
                                    excluded.insert(key_of(argument));
                                }
                            }
                        }
                        SemanticExpressionKind::Lambda { body, graph, .. } => {
                            let mut inners: Vec<&SemanticStatement> = body.iter().collect();
                            if let Some(graph) = graph {
                                for block in graph.blocks.iter() {
                                    inners.extend(block.statements.iter());
                                }
                            }
                            for inner in &inners {
                                for node in SemanticExpressionWalk::all_statement(inner) {
                                    if matches!(
                                        node.kind,
                                        SemanticExpressionKind::Local { .. }
                                            | SemanticExpressionKind::Parameter { .. }
                                    ) {
                                        excluded.insert(key_of(&node));
                                    }
                                }
                                if let SemanticStatementKind::Assign { target, .. } = &inner.kind
                                    && let SemanticExpressionKind::Parameter { index, .. } =
                                        &target.kind
                                {
                                    assigned_parameters.insert(*index);
                                }
                            }
                        }
                        SemanticExpressionKind::Call {
                            structure_return,
                            arguments,
                            parameter_types,
                            ..
                        } => {
                            if let Some(sret) = structure_return
                                && matches!(
                                    sret.kind,
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                )
                            {
                                excluded.insert(key_of(sret));
                            }
                            for (index, argument) in arguments.iter().enumerate() {
                                if matches!(
                                    argument.kind,
                                    SemanticExpressionKind::Local { .. }
                                        | SemanticExpressionKind::Parameter { .. }
                                ) && matches!(
                                    parameter_types.get(index),
                                    Some(TypeConstraint::ManagedByRef { .. })
                                ) {
                                    excluded.insert(key_of(argument));
                                }
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            structure_return: Some(sret),
                            ..
                        } if matches!(
                            sret.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) =>
                        {
                            excluded.insert(key_of(sret));
                        }
                        _ => {}
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(
                        target.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                {
                    let target_key = key_of(target);
                    *assign_counts.entry(target_key).or_insert(0) += 1;
                    if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                        assigned_parameters.insert(*index);
                    }
                    if matches!(
                        value.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) && CopyValuePropagation::is_identity_copy(target, value)
                    {
                        copies.push((target_key, key_of(value)));
                    }
                }
            }
        }

        // 抄写类：抄写边连起来的并查集。只看有成员被写过多次的类。
        let mut parent: IndexMap<i64, i64> = IndexMap::new();
        fn find(parent: &mut IndexMap<i64, i64>, mut key: i64) -> i64 {
            while let Some(up) = parent.get(&key).copied() {
                if up == key {
                    break;
                }
                let grand = parent.get(&up).copied().unwrap_or(up);
                parent.insert(key, grand);
                key = grand;
            }
            key
        }
        for (target, source) in &copies {
            if excluded.contains(target) || excluded.contains(source) || target == source {
                continue;
            }
            parent.entry(*target).or_insert(*target);
            parent.entry(*source).or_insert(*source);
            let left = find(&mut parent, *target);
            let right = find(&mut parent, *source);
            if left != right {
                parent.insert(left, right);
            }
        }
        let mut groups: IndexMap<i64, Vec<i64>> = IndexMap::new();
        for key in parent.keys().copied().collect::<Vec<_>>() {
            let root = find(&mut parent, key);
            groups.entry(root).or_default().push(key);
        }
        let mut members: Vec<Vec<i64>> = groups
            .into_values()
            .filter(|group| {
                group
                    .iter()
                    .any(|key| assign_counts.get(key).copied().unwrap_or(0) >= 2)
            })
            .collect();
        for group in members.iter_mut() {
            group.sort_unstable();
        }
        if members.is_empty() {
            return None;
        }
        let mut slots: IndexMap<i64, usize> = IndexMap::new();
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut class_of: Vec<usize> = Vec::new();
        for (group_index, group) in members.iter().enumerate() {
            let mut class = Vec::new();
            for key in group {
                let slot = slots.len();
                slots.insert(*key, slot);
                class.push(slot);
                class_of.push(group_index);
            }
            classes.push(class);
        }
        let mut representative_array: Vec<Arc<SemanticExpression>> = vec![];
        representative_array.resize_with(slots.len(), || {
            Arc::new(SemanticExpression::local(
                0,
                None,
                TypeConstraint::unknown(khymics_core::evidence::EvidenceSet::empty()),
                khymics_core::evidence::EvidenceSet::empty(),
            ))
        });
        for (key, slot) in &slots {
            representative_array[*slot] = representatives[key].clone();
        }
        let mut analysis = Analysis {
            slots: slots.clone(),
            representatives: representative_array,
            classes,
            class_of,
            definitions: IndexMap::new(),
            origins: vec![0],
            invariant: vec![false],
            entry_values: vec![ABSENT; slots.len()],
            in_states: IndexMap::new(),
        };
        for (key, slot) in &slots {
            if *key < 0 {
                let value = analysis.new_value(*slot, true);
                analysis.entry_values[*slot] = value;
            }
        }
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let Some(slot) = analysis.slot_of(target)
                    && analysis.copy_source(statement).is_none()
                {
                    let invariant = is_invariant(value, &assigned_parameters, 0);
                    let new_value = analysis.new_value(slot, invariant);
                    analysis.definitions.insert((block.id, index), new_value);
                }
            }
        }
        if crate::cached_env!("IL2CPP_TRACE_COPYWEBS") == Some("1") {
            eprintln!(
                "[copywebs] {} classes={} slots={}",
                method.method.declaring_type.full_name(),
                analysis.classes.len(),
                analysis.slots.len()
            );
        }
        if analysis.solve(method) {
            Some(analysis)
        } else {
            None
        }
    }

    fn slot_of(&self, expression: &SemanticExpression) -> Option<usize> {
        if matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            self.slots.get(&key_of(expression)).copied()
        } else {
            None
        }
    }

    fn copy_source(&self, statement: &SemanticStatement) -> Option<usize> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if matches!(
            value.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) && self.slot_of(target).is_some()
            && CopyValuePropagation::is_identity_copy(target, value)
        {
            self.slot_of(value)
        } else {
            None
        }
    }

    fn transfer(&self, statement: &SemanticStatement, state: &mut [i32], block: i32, index: usize) {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return;
        };
        let Some(target_slot) = self.slot_of(target) else {
            return;
        };
        if let Some(source_slot) = self.copy_source(statement) {
            state[target_slot] = state[source_slot];
            return;
        }
        let Some(value_ref) = self.definitions.get(&(block, index)) else {
            return;
        };
        let value = *value_ref;
        if !self.invariant[value as usize] {
            // 这条语句再执行一次：同类里还装着上一次结果的那几颗不再是此刻的值。
            for member in &self.classes[self.class_of[target_slot]] {
                if state[*member] == value {
                    state[*member] = UNKNOWN;
                }
            }
        }
        state[target_slot] = value;
    }

    fn rewrite_reads(
        &self,
        statement: &SemanticStatement,
        state: &[i32],
        replaced: &mut i32,
    ) -> SemanticStatement {
        let any = SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expr| {
                self.slot_of(expr)
                    .is_some_and(|slot| self.replacement(slot, state).is_some())
            });
        if !any {
            return statement.clone();
        }
        let count = std::cell::Cell::new(0i32);
        let next =
            SemanticExpressionMap::map_reads_without_written(statement, &|expression: Arc<
                SemanticExpression,
            >| {
                let Some(slot) = self.slot_of(&expression) else {
                    return expression;
                };
                let Some(root) = self.replacement(slot, state) else {
                    return expression;
                };
                count.set(count.get() + 1);
                match &root.kind {
                    SemanticExpressionKind::Local { .. } => Arc::new(SemanticExpression {
                        kind: root.kind.clone(),
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }),
                    SemanticExpressionKind::Parameter { index, .. } => {
                        // NOTE(port): method parameter lookup needs the method;
                        // representatives already come from the method's
                        // parameter occurrences, so keep the root as-is.
                        let _ = index;
                        root.clone()
                    }
                    _ => expression,
                }
            });
        let count = count.get();
        if count == 0 {
            return statement.clone();
        }
        *replaced += count;
        next
    }

    fn replacement(&self, slot: usize, state: &[i32]) -> Option<Arc<SemanticExpression>> {
        let value = state[slot];
        if value <= 0 {
            return None;
        }
        let origin = self.origins[value as usize];
        if origin != slot && state[origin] == value {
            Some(self.representatives[origin].clone())
        } else {
            None
        }
    }

    /// 块级前向数据流（逆后序工作表）。不收敛时放弃整个方法。
    fn solve(&mut self, method: &SemanticMethod) -> bool {
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let indirect = SemanticReachability::indirect_targets(method);
        let mut successors: IndexMap<i32, (Vec<i32>, Vec<i32>)> = IndexMap::new();
        for block in &method.blocks {
            let mut normal = SemanticReachability::statement_successors(block);
            if block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
            {
                for target in &indirect {
                    if !normal.contains(target) {
                        normal.push(*target);
                    }
                }
            }
            normal.retain(|id| blocks.contains_key(id));
            normal.dedup();
            let mut exceptional: Vec<i32> = block
                .exception_successors
                .iter()
                .copied()
                .filter(|id| blocks.contains_key(id))
                .collect();
            exceptional.dedup();
            successors.insert(block.id, (normal, exceptional));
        }
        let order = reverse_postorder(method.entry_block_id, &successors);
        let mut rank: IndexMap<i32, usize> = IndexMap::new();
        for (index, id) in order.iter().enumerate() {
            rank.insert(*id, index);
        }
        let mut entry = vec![ABSENT; self.slots.len()];
        entry.copy_from_slice(&self.entry_values);
        self.in_states.insert(method.entry_block_id, entry);
        let mut pending: IndexSet<usize> = IndexSet::from([0]);
        let mut budget = 64 * order.len().max(1);
        while !pending.is_empty() {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            let position = *pending.iter().min().expect("pending non-empty");
            pending.shift_remove(&position);
            let Some(id) = order.get(position).copied() else {
                continue;
            };
            let Some(state_in) = self.in_states.get(&id).cloned() else {
                continue;
            };
            let mut state = state_in;
            let block = &blocks[&id];
            let (normal, exceptional) = successors.get(&id).cloned().unwrap_or_default();
            let mut thrown: Option<Vec<i32>> = if exceptional.is_empty() {
                None
            } else {
                Some(state.clone())
            };
            for (index, statement) in block.statements.iter().enumerate() {
                self.transfer(statement, &mut state, id, index);
                if let Some(thrown_state) = thrown.as_deref_mut() {
                    join_states(thrown_state, &state);
                }
            }
            for target in &normal {
                if merge_into(&mut self.in_states, *target, &state)
                    && let Some(pos) = rank.get(target)
                {
                    pending.insert(*pos);
                }
            }
            if let Some(thrown_state) = &thrown {
                for target in &exceptional {
                    if merge_into(&mut self.in_states, *target, thrown_state)
                        && let Some(pos) = rank.get(target)
                    {
                        pending.insert(*pos);
                    }
                }
            }
        }
        true
    }
}

fn merge_into(states: &mut IndexMap<i32, Vec<i32>>, target: i32, flow: &[i32]) -> bool {
    match states.get_mut(&target) {
        None => {
            states.insert(target, flow.to_vec());
            true
        }
        Some(existing) => join_states(existing, flow),
    }
}

/// 逐槽合流：没赋过值的一边不算，两边不同就不知道。
fn join_states(into: &mut [i32], flow: &[i32]) -> bool {
    let mut changed = false;
    for i in 0..into.len() {
        let current = into[i];
        let incoming = flow[i];
        let merged = if current == incoming || incoming == ABSENT {
            current
        } else if current == ABSENT {
            incoming
        } else {
            UNKNOWN
        };
        if merged != current {
            into[i] = merged;
            changed = true;
        }
    }
    changed
}

fn reverse_postorder(entry: i32, successors: &IndexMap<i32, (Vec<i32>, Vec<i32>)>) -> Vec<i32> {
    let mut visited: HashSet<i32> = HashSet::new();
    let mut postorder: Vec<i32> = Vec::new();
    let mut stack: Vec<(i32, usize)> = Vec::new();
    if successors.contains_key(&entry) {
        stack.push((entry, 0));
        visited.insert(entry);
    }
    while let Some((block, next)) = stack.pop() {
        let Some((normal, exceptional)) = successors.get(&block) else {
            continue;
        };
        let total = normal.len() + exceptional.len();
        if next < total {
            stack.push((block, next + 1));
            let successor = if next < normal.len() {
                normal[next]
            } else {
                exceptional[next - normal.len()]
            };
            if successors.contains_key(&successor) && visited.insert(successor) {
                stack.push((successor, 0));
            }
            continue;
        }
        postorder.push(block);
    }
    postorder.reverse();
    postorder
}

/// 每次执行都得出同一个值：只由常量、不被改写的形参与纯算术组成。
fn is_invariant(
    value: &SemanticExpression,
    assigned_parameters: &HashSet<i32>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    match &value.kind {
        SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Parameter { index, .. } => {
            !assigned_parameters.contains(index)
                && !matches!(
                    value.ty,
                    TypeConstraint::ManagedByRef { .. } | TypeConstraint::ManagedValue { .. }
                )
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(
            operator.as_ref(),
            "+" | "-" | "*" | "<<" | ">>" | ">>u" | "&" | "|" | "^"
        ) =>
        {
            is_invariant(left, assigned_parameters, depth + 1)
                && is_invariant(right, assigned_parameters, depth + 1)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert" | "truncate"
            ) =>
        {
            is_invariant(operand, assigned_parameters, depth + 1)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            structure_return,
            ..
        } if matches!(
            name.as_ref(),
            "ptr.add"
                | "arm64.add"
                | "ptr.subtract"
                | "arm64.sub"
                | "arm64.store_writeback"
                | "arm64.address_writeback"
        ) && arguments.len() == 2
            && structure_return.is_none() =>
        {
            arguments
                .iter()
                .all(|a| is_invariant(a, assigned_parameters, depth + 1))
        }
        _ => false,
    }
}
