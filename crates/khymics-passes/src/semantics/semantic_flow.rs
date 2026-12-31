//! Port of `Khymics.Decompiler/Semantics/SemanticFlow.cs`.
//!
//! 语义 IR 上两个小的前向数据流：「必非空」与「必已定义」must 分析，
//! 以及被追踪局部的到达定义。异常边按「块开头的事实」传播。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;

pub struct SemanticFlow;

impl SemanticFlow {
    pub fn predecessors(
        method: &SemanticMethod,
        include_exception_edges: bool,
        extra: Option<&dyn Fn(&SemanticBlock) -> Vec<i32>>,
    ) -> IndexMap<i32, Vec<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in method.blocks.iter() {
            let mut successors = if include_exception_edges {
                SemanticReachability::successors(block)
            } else {
                SemanticReachability::statement_successors(block)
            };
            if let Some(extra) = extra {
                successors.extend(extra(block));
            }
            for successor in successors {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&block.id)
                {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    pub fn reverse_post_order(
        method: &SemanticMethod,
        extra: Option<&dyn Fn(&SemanticBlock) -> Vec<i32>>,
    ) -> Vec<i32> {
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut post: Vec<i32> = Vec::new();
        let mut pending: Vec<(i32, usize)> = Vec::new();
        if blocks.contains_key(&method.entry_block_id) {
            pending.push((method.entry_block_id, 0));
            seen.insert(method.entry_block_id);
        }
        let mut successors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        while let Some((id, next)) = pending.pop() {
            if !successors.contains_key(&id) {
                let block = blocks[&id];
                let mut targets = SemanticReachability::successors(block);
                if let Some(extra) = extra {
                    targets.extend(extra(block));
                }
                let mut distinct: Vec<i32> = Vec::new();
                for target in targets {
                    if blocks.contains_key(&target) && !distinct.contains(&target) {
                        distinct.push(target);
                    }
                }
                successors.insert(id, distinct);
            }
            let targets = successors[&id].clone();
            if next < targets.len() {
                let target = targets[next];
                pending.push((id, next + 1));
                if seen.insert(target) {
                    pending.push((target, 0));
                }
                continue;
            }
            post.push(id);
        }
        post.reverse();
        post
    }

    /// 语句里被当作「按引用传出」的局部。
    pub fn by_ref_locals(expression: &Arc<SemanticExpression>) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        for item in SemanticExpressionWalk::all(Some(expression)) {
            match &item.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && (parameter_types.is_empty()
                                || index >= parameter_types.len()
                                || matches!(
                                    parameter_types[index],
                                    TypeConstraint::ManagedByRef { .. }
                                ))
                        {
                            result.push(*id);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("call.") => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            result.push(*id);
                        }
                    }
                }
                _ => {}
            }
        }
        result
    }
}

fn block_map(method: &SemanticMethod) -> IndexMap<i32, &SemanticBlock> {
    method
        .blocks
        .iter()
        .map(|block| (block.id, block))
        .collect()
}

fn set_eq(left: &IndexSet<i32>, right: &IndexSet<i32>) -> bool {
    left.len() == right.len() && left.iter().all(|item| right.contains(item))
}

/// 局部「必非空」前向分析。
pub struct NonNullFlow {
    entry: IndexMap<i32, IndexSet<i32>>,
    seeds: IndexSet<i32>,
    dereferenced: bool,
}

impl NonNullFlow {
    pub fn compute(
        method: &SemanticMethod,
        always_non_null: &IndexSet<i32>,
        dereferenced: bool,
    ) -> Self {
        let blocks = block_map(method);
        let predecessors = SemanticFlow::predecessors(method, true, None);
        let order = SemanticFlow::reverse_post_order(method, None);
        let mut entry: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let mut exit: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let mut exceptional: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            rounds += 1;
            changed = false;
            for id in &order {
                let mut merged: Option<IndexSet<i32>> = None;
                if *id == method.entry_block_id {
                    merged = Some(IndexSet::new());
                } else {
                    for predecessor in &predecessors[id] {
                        let via_exception =
                            !SemanticReachability::statement_successors(blocks[predecessor])
                                .contains(id);
                        let source = if via_exception { &exceptional } else { &exit };
                        let Some(facts) = source.get(predecessor) else {
                            continue;
                        };
                        match &mut merged {
                            None => merged = Some(facts.clone()),
                            Some(current) => {
                                current.retain(|item| facts.contains(item));
                            }
                        }
                    }
                }
                let Some(merged) = merged else {
                    continue;
                };
                if entry.get(id).is_none_or(|before| !set_eq(before, &merged)) {
                    entry.insert(*id, merged.clone());
                    changed = true;
                }
                let mut state = merged.clone();
                let mut assigned: IndexSet<i32> = IndexSet::new();
                for statement in blocks[id].statements.iter() {
                    Self::transfer(
                        statement,
                        &mut state,
                        always_non_null,
                        &mut assigned,
                        dereferenced,
                    );
                }
                if exit.get(id).is_none_or(|old| !set_eq(old, &state)) {
                    exit.insert(*id, state);
                    changed = true;
                }
                let mut inner = merged.clone();
                inner.retain(|item| !assigned.contains(item));
                if exceptional.get(id).is_none_or(|old| !set_eq(old, &inner)) {
                    exceptional.insert(*id, inner);
                    changed = true;
                }
            }
        }
        Self {
            entry,
            seeds: always_non_null.clone(),
            dereferenced,
        }
    }

    /// 块里第 `index` 条语句之前必非空的局部（块不可达时为空）。
    pub fn non_null_before(&self, block: &SemanticBlock, index: usize) -> IndexSet<i32> {
        let Some(facts) = self.entry.get(&block.id) else {
            return IndexSet::new();
        };
        let mut state = facts.clone();
        let mut assigned: IndexSet<i32> = IndexSet::new();
        for position in 0..index.min(block.statements.len()) {
            Self::transfer(
                &block.statements[position],
                &mut state,
                &self.seeds,
                &mut assigned,
                self.dereferenced,
            );
        }
        state
    }

    /// `tested` 在块的最后一条语句之前是否必非空。
    pub fn is_non_null_at_end(&self, block: &SemanticBlock, tested: &SemanticExpression) -> bool {
        let Some(facts) = self.entry.get(&block.id) else {
            return false;
        };
        let mut state = facts.clone();
        let mut assigned: IndexSet<i32> = IndexSet::new();
        let limit = block.statements.len().saturating_sub(1);
        for index in 0..limit {
            Self::transfer(
                &block.statements[index],
                &mut state,
                &self.seeds,
                &mut assigned,
                self.dereferenced,
            );
        }
        Self::is_non_null(tested, &state, &self.seeds)
    }

    fn transfer(
        statement: &SemanticStatement,
        state: &mut IndexSet<i32>,
        always_non_null: &IndexSet<i32>,
        assigned: &mut IndexSet<i32>,
        dereferenced: bool,
    ) {
        // 先记解引用（求值在前），再按引用实参 / 赋值目标丢事实。
        if dereferenced {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    Self::dereference(target, state);
                    Self::dereference(value, state);
                }
                SemanticStatementKind::Expression { value } => {
                    Self::dereference(value, state);
                }
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    Self::dereference(condition, state);
                }
                _ => {}
            }
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                for id in SemanticFlow::by_ref_locals(value) {
                    state.shift_remove(&id);
                    assigned.insert(id);
                }
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    assigned.insert(*id);
                    if Self::is_non_null(value, state, always_non_null) {
                        state.insert(*id);
                    } else {
                        state.shift_remove(id);
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                for id in SemanticFlow::by_ref_locals(value) {
                    state.shift_remove(&id);
                    assigned.insert(id);
                }
            }
            _ => {}
        }
    }

    fn dereference(expression: &SemanticExpression, state: &mut IndexSet<i32>) {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                Self::mark(receiver, state);
                Self::dereference(receiver, state);
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } => {
                Self::mark(receiver, state);
                Self::dereference(receiver, state);
                for argument in arguments.iter() {
                    Self::dereference(argument, state);
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::mark(array, state);
                Self::dereference(array, state);
                Self::dereference(index, state);
                if let Some(trailing) = second {
                    Self::dereference(trailing, state);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) => {
                if let Some(condition) = arguments.first() {
                    Self::dereference(condition, state);
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                Self::dereference(left, state);
                if !matches!(operator.as_ref(), "&&" | "||") {
                    Self::dereference(right, state);
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::dereference(operand, state);
            }
            _ => {}
        }
    }

    fn mark(receiver: &SemanticExpression, state: &mut IndexSet<i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
            state.insert(*id);
        }
    }

    fn is_non_null(
        value: &SemanticExpression,
        state: &IndexSet<i32>,
        always_non_null: &IndexSet<i32>,
    ) -> bool {
        match &value.kind {
            SemanticExpressionKind::Lambda { .. } | SemanticExpressionKind::NewArray { .. } => true,
            SemanticExpressionKind::NewObject { .. } => {
                !matches!(value.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            } => true,
            SemanticExpressionKind::Local { id, .. } => {
                state.contains(id) || always_non_null.contains(id)
            }
            _ => false,
        }
    }
}

use khymics_core::ir::ConstValue;

/// 局部「必已定义」前向分析：返回被读时不是每条路径都已赋过值的局部。
pub struct DefiniteAssignment;

impl DefiniteAssignment {
    pub fn unassigned_reads(
        method: &SemanticMethod,
        tracked: &IndexSet<i32>,
        virtual_reads: Option<&dyn Fn(&SemanticExpression) -> Vec<i32>>,
    ) -> IndexSet<i32> {
        let mut result: IndexSet<i32> = IndexSet::new();
        let blocks = block_map(method);
        let predecessors = SemanticFlow::predecessors(method, true, None);
        let order = SemanticFlow::reverse_post_order(method, None);
        let mut entry: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let mut exit: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            rounds += 1;
            changed = false;
            for id in &order {
                let mut merged: Option<IndexSet<i32>> = None;
                if *id == method.entry_block_id {
                    merged = Some(IndexSet::new());
                } else {
                    for predecessor in &predecessors[id] {
                        // 异常边带走的是块开头的事实：块里的赋值不一定在抛出前发生。
                        let via_exception =
                            !SemanticReachability::statement_successors(blocks[predecessor])
                                .contains(id);
                        let source = if via_exception { &entry } else { &exit };
                        let Some(facts) = source.get(predecessor) else {
                            continue;
                        };
                        match &mut merged {
                            None => merged = Some(facts.clone()),
                            Some(current) => {
                                current.retain(|item| facts.contains(item));
                            }
                        }
                    }
                }
                let Some(merged) = merged else {
                    continue;
                };
                entry.insert(*id, merged.clone());
                let mut state = merged;
                for statement in blocks[id].statements.iter() {
                    Self::step(statement, &mut state, tracked, None, virtual_reads);
                }
                if exit.get(id).is_none_or(|old| !set_eq(old, &state)) {
                    exit.insert(*id, state);
                    changed = true;
                }
            }
        }
        for id in &order {
            let Some(facts) = entry.get(id) else {
                continue;
            };
            let mut state = facts.clone();
            for statement in blocks[id].statements.iter() {
                Self::step(
                    statement,
                    &mut state,
                    tracked,
                    Some(&mut result),
                    virtual_reads,
                );
            }
        }
        result
    }

    fn step(
        statement: &SemanticStatement,
        state: &mut IndexSet<i32>,
        tracked: &IndexSet<i32>,
        mut violations: Option<&mut IndexSet<i32>>,
        virtual_reads: Option<&dyn Fn(&SemanticExpression) -> Vec<i32>>,
    ) {
        fn read(
            expression: Option<&Arc<SemanticExpression>>,
            state: &IndexSet<i32>,
            tracked: &IndexSet<i32>,
            violations: &mut Option<&mut IndexSet<i32>>,
            virtual_reads: Option<&dyn Fn(&SemanticExpression) -> Vec<i32>>,
        ) {
            let Some(violations) = violations.as_deref_mut() else {
                return;
            };
            let Some(expression) = expression else {
                return;
            };
            for item in SemanticExpressionWalk::all(Some(expression)) {
                if let SemanticExpressionKind::Local { id, .. } = &item.kind
                    && tracked.contains(id)
                    && !state.contains(id)
                {
                    violations.insert(*id);
                }
                if let Some(virtual_reads) = virtual_reads {
                    for id in virtual_reads(&item) {
                        if tracked.contains(&id) && !state.contains(&id) {
                            violations.insert(id);
                        }
                    }
                }
            }
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                read(Some(value), state, tracked, &mut violations, virtual_reads);
                for id in SemanticFlow::by_ref_locals(value) {
                    state.insert(id);
                }
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    state.insert(*id);
                }
            }
            SemanticStatementKind::Assign { target, value } => {
                read(Some(target), state, tracked, &mut violations, virtual_reads);
                read(Some(value), state, tracked, &mut violations, virtual_reads);
            }
            _ => {
                for root in SemanticExpressionWalk::roots(statement) {
                    read(Some(&root), state, tracked, &mut violations, virtual_reads);
                }
            }
        }
    }
}

/// 被追踪局部的到达定义（块级前向 may 分析，语句粒度回放）。
#[derive(Default)]
pub struct TrackedReachingDefinitions {
    reads: Vec<(i32, Option<Arc<SemanticExpression>>, i32)>,
}

type DefState = IndexMap<i32, IndexSet<(i32, i32)>>;

impl TrackedReachingDefinitions {
    pub fn compute(method: &SemanticMethod, tracked: &IndexSet<i32>) -> Self {
        let mut result = Self::default();
        let blocks = block_map(method);
        let predecessors = SemanticFlow::predecessors(method, true, None);
        let order = SemanticFlow::reverse_post_order(method, None);
        let mut entry: IndexMap<i32, DefState> = IndexMap::new();
        let mut exit: IndexMap<i32, DefState> = IndexMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            rounds += 1;
            changed = false;
            for id in &order {
                let mut merged: Option<DefState> = None;
                if *id == method.entry_block_id {
                    merged = Some(
                        tracked
                            .iter()
                            .map(|local| (*local, IndexSet::from([(-1, -1)])))
                            .collect(),
                    );
                } else {
                    for predecessor in &predecessors[id] {
                        let via_exception =
                            !SemanticReachability::statement_successors(blocks[predecessor])
                                .contains(id);
                        let source = if via_exception { &entry } else { &exit };
                        let Some(facts) = source.get(predecessor) else {
                            continue;
                        };
                        let merged = merged.get_or_insert_with(|| {
                            tracked
                                .iter()
                                .map(|local| (*local, IndexSet::new()))
                                .collect::<DefState>()
                        });
                        for (local, defs) in facts.iter() {
                            merged
                                .entry(*local)
                                .or_default()
                                .extend(defs.iter().copied());
                        }
                    }
                }
                let Some(merged) = merged else {
                    continue;
                };
                entry.insert(*id, merged.clone());
                let mut state = merged;
                for (index, statement) in blocks[id].statements.iter().enumerate() {
                    Self::step(statement, *id, index, &mut state, tracked, None, &blocks);
                }
                if exit.get(id).is_none_or(|old| !Self::same(old, &state)) {
                    exit.insert(*id, state);
                    changed = true;
                }
            }
        }
        for id in &order {
            let Some(facts) = entry.get(id) else {
                continue;
            };
            let mut state = facts.clone();
            for (index, statement) in blocks[id].statements.iter().enumerate() {
                Self::step(
                    statement,
                    *id,
                    index,
                    &mut state,
                    tracked,
                    Some(&mut result.reads),
                    &blocks,
                );
            }
        }
        result
    }

    /// 每个读点的每条到达定义与它所在的块：`Definition` 为空表示「未定义 / 不透明」。
    pub fn reads_with_definitions(&self) -> &[(i32, Option<Arc<SemanticExpression>>, i32)] {
        &self.reads
    }

    fn same(left: &DefState, right: &DefState) -> bool {
        left.len() == right.len()
            && left.iter().all(|(key, value)| {
                right.get(key).is_some_and(|other| {
                    value.len() == other.len() && value.iter().all(|item| other.contains(item))
                })
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        statement: &SemanticStatement,
        block: i32,
        index: usize,
        state: &mut DefState,
        tracked: &IndexSet<i32>,
        mut sink: Option<&mut Vec<(i32, Option<Arc<SemanticExpression>>, i32)>>,
        blocks: &IndexMap<i32, &SemanticBlock>,
    ) {
        fn read(
            expression: Option<&Arc<SemanticExpression>>,
            state: &DefState,
            tracked: &IndexSet<i32>,
            sink: &mut Option<&mut Vec<(i32, Option<Arc<SemanticExpression>>, i32)>>,
            blocks: &IndexMap<i32, &SemanticBlock>,
        ) {
            let Some(sink) = sink.as_deref_mut() else {
                return;
            };
            let Some(expression) = expression else {
                return;
            };
            for item in SemanticExpressionWalk::all(Some(expression)) {
                let SemanticExpressionKind::Local { id, .. } = &item.kind else {
                    continue;
                };
                if !tracked.contains(id) {
                    continue;
                }
                let Some(defs) = state.get(id) else {
                    continue;
                };
                for (def_block, def_index) in defs.iter().copied() {
                    if def_block < 0 {
                        sink.push((*id, None, def_block));
                    } else if let Some(owner) = blocks.get(&def_block)
                        && def_index >= 0
                        && (def_index as usize) < owner.statements.len()
                        && let SemanticStatementKind::Assign { value, .. } =
                            &owner.statements[def_index as usize].kind
                    {
                        sink.push((*id, Some(value.clone()), def_block));
                    } else {
                        sink.push((*id, None, def_block));
                    }
                }
            }
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                read(Some(value), state, tracked, &mut sink, blocks);
                for id in SemanticFlow::by_ref_locals(value) {
                    if tracked.contains(&id) {
                        state.insert(id, IndexSet::from([(-2, -2)]));
                    }
                }
                if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && tracked.contains(id)
                {
                    state.insert(*id, IndexSet::from([(block, index as i32)]));
                }
            }
            SemanticStatementKind::Assign { target, value } => {
                read(Some(target), state, tracked, &mut sink, blocks);
                read(Some(value), state, tracked, &mut sink, blocks);
            }
            _ => {
                for root in SemanticExpressionWalk::roots(statement) {
                    read(Some(&root), state, tracked, &mut sink, blocks);
                }
            }
        }
    }
}
