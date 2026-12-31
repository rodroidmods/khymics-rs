//! Port of `Khymics.Decompiler/Semantics/SemanticReachability.cs`.
//!
//! 块级可达性：入口出发、语句后继并上跳转表登记的 case；带跳转表的间接分支
//! 的目标只从表来。`UseJumpTables` 的 `AsyncLocal` 换 thread_local。

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::semantic_jump_tables::SemanticJumpTables;

thread_local! {
    static CURRENT_JUMP_TABLES: RefCell<Option<JumpTableRegistry>> = RefCell::new(None);
}

fn no_table_edges() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_NO_TABLE_EDGES") == Some("1"))
}

/// 离开作用域时恢复先前登记的跳转表。
pub struct JumpTablesRestore {
    previous: Option<JumpTableRegistry>,
}

impl Drop for JumpTablesRestore {
    fn drop(&mut self) {
        CURRENT_JUMP_TABLES.with(|current| {
            *current.borrow_mut() = self.previous.take();
        });
    }
}

pub struct SemanticReachability;

pub(crate) static C_REACH_KEEP: crate::prof::Counter = crate::prof::Counter::new("reach.keep_reachable");
pub(crate) static C_REACH_SUCCESSORS: crate::prof::Counter = crate::prof::Counter::new("reach.successors");

impl SemanticReachability {
    pub fn use_jump_tables(registry: Option<JumpTableRegistry>) -> JumpTablesRestore {
        let previous = CURRENT_JUMP_TABLES.with(|current| {
            let mut slot = current.borrow_mut();
            let previous = slot.take();
            *slot = registry;
            previous
        });
        JumpTablesRestore { previous }
    }

    pub fn current_registry() -> Option<JumpTableRegistry> {
        CURRENT_JUMP_TABLES.with(|current| current.borrow().clone())
    }

    pub fn keep_reachable<B>(
        method: &SemanticMethod,
        rewritten: &IndexMap<i32, B>,
    ) -> SemanticMethod
    where
        B: std::borrow::Borrow<SemanticBlock>,
    {
        C_REACH_KEEP.time(|| Self::keep_reachable_inner(method, rewritten))
    }

    fn keep_reachable_inner<B>(
        method: &SemanticMethod,
        rewritten: &IndexMap<i32, B>,
    ) -> SemanticMethod
    where
        B: std::borrow::Borrow<SemanticBlock>,
    {
        // 只借用（改写过的取 rewritten，其余取原块），不为每个块克隆一份。
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                (
                    block.id,
                    rewritten
                        .get(&block.id)
                        .map(|rewritten| rewritten.borrow())
                        .unwrap_or(block),
                )
            })
            .collect();

        // 没有任何块能由表到达（表没登记全）时，所有块都留着（switch 的 case
        // 可能只被表记住，保守起见不删）。
        let mut indirect = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            });
        let tables = if indirect {
            Self::table_successors(&blocks)
        } else {
            None
        };
        let mut reachable: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = vec![method.entry_block_id];
        while let Some(current) = pending.pop() {
            if !reachable.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            Self::for_each_successor(block, &mut |successor| pending.push(successor));
            if let Some(tables) = &tables
                && let Some(targets) = tables.get(&block.id)
            {
                for successor in targets.iter() {
                    pending.push(*successor);
                }
            }
        }

        indirect &= tables.is_none();

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in method.blocks.iter() {
            if indirect || reachable.contains(&block.id) {
                result.add_block(blocks[&block.id].clone());
            }
        }
        result.copy_metadata_from(method, true);
        result
    }

    /// 一条恒走的空跳链的落点。
    pub fn converge(blocks: &IndexMap<i32, SemanticBlock>, entry: i32) -> i32 {
        let mut current = entry;
        let mut visited: IndexSet<i32> = IndexSet::new();
        while visited.insert(current)
            && let Some(block) = blocks.get(&current)
            && block.exception_successors.is_empty()
            && matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::Branch { .. })
            )
            && block.statements[..block.statements.len() - 1]
                .iter()
                .all(|statement| matches!(statement.kind, SemanticStatementKind::Assign { .. }))
        {
            match block.statements.last().map(|statement| &statement.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    current = *target_block;
                }
                _ => break,
            }
        }
        current
    }

    /// 语句级可达的块号（catch / resume 的 cookie 等靠异常边活着的块也在内）。
    pub fn statement_reachable(method: &SemanticMethod) -> IndexSet<i32> {
        let blocks = Self::block_map(method);
        let indirect = Self::indirect_targets(method);
        let mut reachable: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = vec![method.entry_block_id];
        while let Some(current) = pending.pop() {
            if !reachable.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            Self::for_each_statement_successor(block, &mut |successor| pending.push(successor));
            for successor in Self::indirect_successors(block, &indirect) {
                pending.push(successor);
            }
        }
        reachable
    }

    /// 活跃性分析用的后继：有间接分支的块保守地指向全部块。
    pub fn liveness_successors(blocks: &[SemanticBlock]) -> IndexMap<i32, Vec<i32>> {
        let everywhere: Vec<i32> = blocks.iter().map(|block| block.id).collect();
        blocks
            .iter()
            .map(|block| {
                let successors = if block.statements.iter().any(|statement| {
                    matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                }) {
                    everywhere.clone()
                } else {
                    let mut seen: Vec<i32> = Vec::new();
                    for successor in Self::successors(block) {
                        if !seen.contains(&successor) {
                            seen.push(successor);
                        }
                    }
                    seen
                };
                (block.id, successors)
            })
            .collect()
    }

    /// 间接分支（switch）可能去到的块号：登记了的走表，没登记的回落到「没人指向的块」。
    pub fn indirect_targets(method: &SemanticMethod) -> Vec<i32> {
        if !method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        }) {
            return Vec::new();
        }
        if let Some(tables) = Self::table_successors(&Self::block_map(method)) {
            let mut result: Vec<i32> = Vec::new();
            for targets in tables.values() {
                for target in targets {
                    if !result.contains(target) {
                        result.push(*target);
                    }
                }
            }
            return result;
        }
        let mut targeted: IndexSet<i32> = IndexSet::from([method.entry_block_id]);
        for block in method.blocks.iter() {
            targeted.extend(Self::statement_successors(block));
            targeted.extend(block.exception_successors.iter().copied());
        }
        method
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|id| !targeted.contains(id))
            .collect()
    }

    fn table_successors<B: std::borrow::Borrow<SemanticBlock>>(
        blocks: &IndexMap<i32, B>,
    ) -> Option<IndexMap<i32, Vec<i32>>> {
        let registry = Self::current_registry()?;
        let ids: IndexSet<i32> = blocks.keys().copied().collect();
        let mut result: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in blocks.values() {
            let block: &SemanticBlock = block.borrow();
            if block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                let targets = SemanticJumpTables::targets(block, Some(&registry), &ids)?;
                if targets.is_empty() {
                    return None;
                }
                result.insert(block.id, targets);
            }
        }
        Some(result)
    }

    fn indirect_successors(block: &SemanticBlock, targets: &[i32]) -> Vec<i32> {
        if !targets.is_empty()
            && block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        {
            targets.to_vec()
        } else {
            Vec::new()
        }
    }

    /// 赋值语句所在块的可达性（异常边上的定义不算数）。
    pub fn assignment_reachable(method: &SemanticMethod) -> IndexSet<i32> {
        let reachable = Self::statement_reachable(method);
        let live = Self::reachable(method);
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in method.blocks.iter() {
            if !live.contains(&block.id) {
                continue;
            }
            Self::for_each_statement_successor(block, &mut |successor| {
                predecessors.entry(successor).or_default().push(block.id);
            });
        }
        let mut pending: Vec<i32> = reachable.iter().copied().collect();
        let mut result = reachable;
        while let Some(current) = pending.pop() {
            let Some(list) = predecessors.get(&current) else {
                continue;
            };
            for predecessor in list {
                if result.insert(*predecessor) {
                    pending.push(*predecessor);
                }
            }
        }
        result
    }

    /// 含异常处理器边的可达块（catch 块靠 throw 活着）。
    pub fn with_handlers(method: &SemanticMethod) -> IndexSet<i32> {
        Self::reachable(method)
    }

    fn reachable(method: &SemanticMethod) -> IndexSet<i32> {
        let blocks = Self::block_map(method);
        let indirect = Self::indirect_targets(method);
        let mut reachable: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = vec![method.entry_block_id];
        while let Some(current) = pending.pop() {
            if !reachable.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            Self::for_each_successor(block, &mut |successor| pending.push(successor));
            for successor in Self::indirect_successors(block, &indirect) {
                pending.push(successor);
            }
        }
        reachable
    }

    pub fn successors(block: &SemanticBlock) -> Vec<i32> {
        C_REACH_SUCCESSORS.time(|| Self::successors_inner(block))
    }

    fn successors_inner(block: &SemanticBlock) -> Vec<i32> {
        let mut result = Self::statement_successors(block);
        result.extend(block.exception_successors.iter().copied());
        result
    }

    /// 逐条把语句级后继交给 `visit`（不建临时 `Vec`）。
    pub fn for_each_statement_successor(block: &SemanticBlock, visit: &mut impl FnMut(i32)) {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => visit(*target_block),
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    visit(*true_block);
                    visit(*false_block);
                }
                SemanticStatementKind::IndirectBranch { .. }
                    if !no_table_edges()
                        && let Some(registry) = Self::current_registry()
                        && let Some(targets) =
                            SemanticJumpTables::registered(statement, &registry) =>
                {
                    for target in targets {
                        visit(target);
                    }
                }
                _ => {}
            }
        }
    }

    /// 语句级后继加异常边（`successors` 的零分配版）。
    pub fn for_each_successor(block: &SemanticBlock, visit: &mut impl FnMut(i32)) {
        Self::for_each_statement_successor(block, visit);
        for successor in block.exception_successors.iter() {
            visit(*successor);
        }
    }

    pub fn statement_successors(block: &SemanticBlock) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        Self::for_each_statement_successor(block, &mut |successor| result.push(successor));
        result
    }

    /// 按计划表把表达式换掉（结构相等查找）；没换过的块原样不动。
    pub fn replace_by_reference(
        method: &SemanticMethod,
        plan: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
    ) -> SemanticMethod {
        fn lookup(
            plan: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
            expression: &Arc<SemanticExpression>,
        ) -> Option<Arc<SemanticExpression>> {
            plan.iter()
                .find(|(from, _)| from.as_ref() == expression.as_ref())
                .map(|(_, to)| to.clone())
        }

        fn go(
            plan: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
            expression: &Arc<SemanticExpression>,
        ) -> Arc<SemanticExpression> {
            let current = lookup(plan, expression).unwrap_or_else(|| expression.clone());
            let rebuilt: Option<SemanticExpressionKind> = match &current.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static,
                } => {
                    let next = go(plan, receiver);
                    if Arc::ptr_eq(&next, receiver) {
                        None
                    } else {
                        Some(SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(next),
                            is_static: *is_static,
                        })
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } => {
                    let next_left = go(plan, left);
                    let next_right = go(plan, right);
                    if Arc::ptr_eq(&next_left, left) && Arc::ptr_eq(&next_right, right) {
                        None
                    } else {
                        Some(SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: next_left,
                            right: next_right,
                        })
                    }
                }
                SemanticExpressionKind::Unary { operator, operand } => {
                    let next = go(plan, operand);
                    if Arc::ptr_eq(&next, operand) {
                        None
                    } else {
                        Some(SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: next,
                        })
                    }
                }
                SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    dispatch,
                    parameter_types,
                    structure_return,
                    inlined_accessor,
                    inlined_field,
                    hidden_method_info,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                } => {
                    let next_receiver = receiver.as_ref().map(|callee| go(plan, callee));
                    let pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = arguments
                        .iter()
                        .map(|argument| {
                            let tmp = Arc::new(argument.clone());
                            let next = go(plan, &tmp);
                            (tmp, next)
                        })
                        .collect();
                    let next_arguments: Vec<SemanticExpression> =
                        pairs.iter().map(|(_, next)| (**next).clone()).collect();
                    let arguments_same = pairs.iter().all(|(tmp, next)| Arc::ptr_eq(tmp, next));
                    let receiver_same = match (&next_receiver, receiver) {
                        (None, None) => true,
                        (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                        _ => false,
                    };
                    if receiver_same && arguments_same {
                        None
                    } else {
                        Some(SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: next_receiver,
                            arguments: Arc::from(next_arguments),
                            dispatch: dispatch.clone(),
                            parameter_types: parameter_types.clone(),
                            structure_return: structure_return.clone(),
                            inlined_accessor: *inlined_accessor,
                            inlined_field: inlined_field.clone(),
                            hidden_method_info: hidden_method_info.clone(),
                            runtime_method_stack_offset: *runtime_method_stack_offset,
                            generic_arguments_proven: *generic_arguments_proven,
                            instance_value_return: instance_value_return.clone(),
                            usage_instance: usage_instance.clone(),
                            receiver_read: *receiver_read,
                            limited_argument: *limited_argument,
                            is_fully_shared_callee: *is_fully_shared_callee,
                            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                        })
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                    name,
                    arguments,
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                } => {
                    let pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = arguments
                        .iter()
                        .map(|argument| {
                            let tmp = Arc::new(argument.clone());
                            let next = go(plan, &tmp);
                            (tmp, next)
                        })
                        .collect();
                    if pairs.iter().all(|(tmp, next)| Arc::ptr_eq(tmp, next)) {
                        None
                    } else {
                        let next_arguments: Vec<SemanticExpression> =
                            pairs.iter().map(|(_, next)| (**next).clone()).collect();
                        Some(SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(next_arguments),
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        })
                    }
                }
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    parameter_types,
                    members,
                    collection_items,
                } => {
                    let pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = arguments
                        .iter()
                        .map(|argument| {
                            let tmp = Arc::new(argument.clone());
                            let next = go(plan, &tmp);
                            (tmp, next)
                        })
                        .collect();
                    if pairs.iter().all(|(tmp, next)| Arc::ptr_eq(tmp, next)) {
                        None
                    } else {
                        let next_arguments: Vec<SemanticExpression> =
                            pairs.iter().map(|(_, next)| (**next).clone()).collect();
                        Some(SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(next_arguments),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        })
                    }
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } => {
                    let next_array = go(plan, array);
                    let next_index = go(plan, index);
                    let next_second = second.as_ref().map(|trailing| go(plan, trailing));
                    let second_same = match (&next_second, second) {
                        (None, None) => true,
                        (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                        _ => false,
                    };
                    if Arc::ptr_eq(&next_array, array)
                        && Arc::ptr_eq(&next_index, index)
                        && second_same
                    {
                        None
                    } else {
                        Some(SemanticExpressionKind::ArrayElement {
                            array: next_array,
                            index: next_index,
                            second: next_second,
                            extra_indices: extra_indices.clone(),
                        })
                    }
                }
                SemanticExpressionKind::Await { expression: inner } => {
                    let next = go(plan, inner);
                    if Arc::ptr_eq(&next, inner) {
                        None
                    } else {
                        Some(SemanticExpressionKind::Await { expression: next })
                    }
                }
                _ => None,
            };
            match rebuilt {
                Some(kind) => Arc::new(SemanticExpression {
                    kind,
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                }),
                None => current,
            }
        }

        fn go_statement(
            plan: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
            statement: &SemanticStatement,
        ) -> Option<SemanticStatement> {
            let kind = match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    let new_target = go(plan, target);
                    let new_value = go(plan, value);
                    if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                        return None;
                    }
                    SemanticStatementKind::Assign {
                        target: new_target,
                        value: new_value,
                    }
                }
                SemanticStatementKind::Expression { value } => {
                    let new_value = go(plan, value);
                    if Arc::ptr_eq(&new_value, value) {
                        return None;
                    }
                    SemanticStatementKind::Expression { value: new_value }
                }
                SemanticStatementKind::Return { value: Some(value) } => {
                    let new_value = go(plan, value);
                    if Arc::ptr_eq(&new_value, value) {
                        return None;
                    }
                    SemanticStatementKind::Return {
                        value: Some(new_value),
                    }
                }
                SemanticStatementKind::Throw {
                    value,
                    runtime_raised,
                    is_rethrow,
                } => {
                    let new_value = go(plan, value);
                    if Arc::ptr_eq(&new_value, value) {
                        return None;
                    }
                    SemanticStatementKind::Throw {
                        value: new_value,
                        runtime_raised: *runtime_raised,
                        is_rethrow: *is_rethrow,
                    }
                }
                SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } => {
                    let next_arguments: Vec<SemanticExpression> = arguments
                        .iter()
                        .map(|argument| {
                            let tmp = Arc::new(argument.clone());
                            (*go(plan, &tmp)).clone()
                        })
                        .collect();
                    if next_arguments
                        .iter()
                        .zip(arguments.iter())
                        .all(|(new, old)| new == old)
                    {
                        return None;
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(next_arguments),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    }
                }
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    let new_condition = go(plan, condition);
                    if Arc::ptr_eq(&new_condition, condition) {
                        return None;
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition: new_condition,
                        true_block: *true_block,
                        false_block: *false_block,
                    }
                }
                SemanticStatementKind::IndirectBranch { target } => {
                    let new_target = go(plan, target);
                    if Arc::ptr_eq(&new_target, target) {
                        return None;
                    }
                    SemanticStatementKind::IndirectBranch { target: new_target }
                }
                _ => return None,
            };
            Some(SemanticStatement {
                kind,
                evidence: statement.evidence.clone(),
            })
        }

        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            let mut changed = false;
            let mut rebuilt: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                match go_statement(plan, statement) {
                    Some(next) => {
                        changed = true;
                        rebuilt.push(next);
                    }
                    None => rebuilt.push(statement.clone()),
                }
            }
            if changed {
                blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(rebuilt),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if blocks.is_empty() {
            method.clone()
        } else {
            Self::keep_reachable(method, &blocks)
        }
    }

    fn block_map(method: &SemanticMethod) -> IndexMap<i32, &SemanticBlock> {
        method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect()
    }
}
