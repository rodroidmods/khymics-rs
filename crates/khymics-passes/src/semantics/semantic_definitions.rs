//! Port of `Khymics.Decompiler/Semantics/SemanticDefinitions.cs`.
//!
//! 局部到它定义式的映射：单赋值收集、拷回环剔除、metadata 不变值合并、
//! 顺定义解引用、语句级到达定义（带快照缓存）。
//! NOTE(port): 快照弱表换 thread_local 指针键表（按块数失效，同 C# 的计数失效）；
//! `Reaching` 的 reachable 参数不再按引用与快照比对，直接按它现算前驱（结果同）。

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ByRefDirection, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::object_header_load::ObjectHeaderLoad;
use super::register_lanes::LOAD as REGISTER_LANES_LOAD;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// 块号 → 局部号 → 该局部被赋值的语句下标（升序）。
type AssignmentIndex = IndexMap<i32, IndexMap<i32, Vec<usize>>>;

pub struct SemanticDefinitions;

struct MethodSnapshots {
    reaching_block_count: i32,
    reaching: Option<
        std::rc::Rc<(
            IndexSet<i32>,
            IndexMap<i32, SemanticBlock>,
            IndexMap<i32, Vec<i32>>,
            AssignmentIndex,
        )>,
    >,
    handler_block_count: i32,
    handler: Option<std::rc::Rc<(IndexSet<i32>, IndexMap<i32, Vec<i32>>)>>,
}

thread_local! {
    static SNAPSHOTS: RefCell<IndexMap<usize, MethodSnapshots>> = RefCell::new(IndexMap::new());
}

fn method_identity(method: &SemanticMethod) -> u64 {
    // 方法身份（声明类型名 + 方法名 + token）：地址会被复用，光看块号 / 语句数
    // 两个形状相同的方法会撞上，把上一个方法的定义 / 快照当成这个方法的。
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for byte in method.method.declaring_type.name.as_bytes() {
        mix(*byte as u64);
    }
    for byte in method.method.name.as_bytes() {
        mix(*byte as u64);
    }
    mix(method.method.token.unwrap_or(u32::MAX) as u64);
    hash
}

fn snapshot_key(method: &SemanticMethod) -> usize {
    // 方法在趟与趟之间按值搬动、地址会被复用：键里带上块号 / 语句数的指纹，
    // 内容变了就换键（旧快照随之丢弃），不会把上一个方法的快照当成这个方法的。
    let mut hash: u64 = method_identity(method);
    for block in method.blocks.iter() {
        hash ^= block.id as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        hash ^= block.statements.len() as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (method as *const SemanticMethod as usize) ^ ((hash as usize).rotate_left(17))
}

/// 线程内只留最近一个方法的快照：以前按方法地址只增不删，每个方法（以及每次
/// 搬动后的新地址）都留一份整方法块表的深拷贝，跑完整导出能涨到十几 GB。
fn with_snapshot_entry<T>(
    key: usize,
    build: impl FnOnce(&mut MethodSnapshots) -> T,
) -> T {
    SNAPSHOTS.with(|snapshots| {
        let mut snapshots = snapshots.borrow_mut();
        if snapshots.len() != 1 || !snapshots.contains_key(&key) {
            snapshots.clear();
        }
        let entry = snapshots.entry(key).or_insert(MethodSnapshots {
            reaching_block_count: -1,
            reaching: None,
            handler_block_count: -1,
            handler: None,
        });
        build(entry)
    })
}

pub(crate) static C_DEFS_COLLECT: crate::prof::Counter = crate::prof::Counter::new("defs.collect");
pub(crate) static C_DEFS_REACHING: crate::prof::Counter = crate::prof::Counter::new("defs.reaching");

fn collect_fingerprint(method: &SemanticMethod) -> u64 {
    let mut hash: u64 = method_identity(method);
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(method.blocks.len() as u64);
    for block in method.blocks.iter() {
        mix(block.id as u64);
        mix(block.statements.len() as u64);
        mix(block.statements.as_ptr() as usize as u64);
        mix(block.exception_successors.as_ptr() as usize as u64);
    }
    hash
}

thread_local! {
    static COLLECT_CACHE: std::cell::RefCell<Option<(u64, std::rc::Rc<Definitions>)>> =
        const { std::cell::RefCell::new(None) };
}

impl SemanticDefinitions {
    /// 写一次（或每次同一棵纯表达式）的局部记定义；by-ref 出口与部分写过的丢掉。
    pub fn collect(method: &SemanticMethod) -> Definitions {
        let key = collect_fingerprint(method);
        COLLECT_CACHE.with(|cache| {
            if let Some((cached_key, definitions)) = cache.borrow().as_ref()
                && *cached_key == key
            {
                return (**definitions).clone();
            }
            let definitions = std::rc::Rc::new(Self::collect_reachable(method, None));
            *cache.borrow_mut() = Some((key, definitions.clone()));
            (*definitions).clone()
        })
    }

    pub fn collect_reachable(
        method: &SemanticMethod,
        reachable: Option<&IndexSet<i32>>,
    ) -> Definitions {
        C_DEFS_COLLECT.time(|| Self::collect_reachable_inner(method, reachable))
    }

    fn collect_reachable_inner(
        method: &SemanticMethod,
        reachable: Option<&IndexSet<i32>>,
    ) -> Definitions {
        let mut assigns: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in method.blocks.iter() {
            if reachable.is_some_and(|set| !set.contains(&block.id)) {
                continue;
            }
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    continue;
                };
                // `x = x` 什么也没定义。
                if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == *target_id)
                {
                    continue;
                }
                assigns.entry(*target_id).or_default().push(value.clone());
            }
        }

        // lambda 体里给外层局部的赋值也是定义（只收外层编号段）。
        for block in method.blocks.iter() {
            if reachable.is_some_and(|set| !set.contains(&block.id)) {
                continue;
            }
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |lambda| {
                    if !matches!(&lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                        return;
                    }
                    for inner in lambda.body_statements() {
                        if let SemanticStatementKind::Assign { target, value } = &inner.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && *id < SemanticLocalRenumbering::NESTED_BASE
                        {
                            assigns.entry(*id).or_default().push(value.clone());
                        }
                    }
                });
            }
        }

        let by_ref = Self::by_ref_arguments(method, reachable);
        let partial = Self::partially_written(method, reachable);
        let mut definitions: Definitions = IndexMap::new();
        for (id, values) in assigns.iter() {
            if by_ref.contains(id) || partial.contains(id) {
                continue;
            }
            // `p = p + 8` 写一次也是递推。
            if values.len() == 1 {
                if !Self::mentions_local(&values[0], *id) {
                    definitions.insert(*id, values[0].clone());
                }
                continue;
            }
            if let Some(expression) = Self::try_uniform(values)
                && !Self::mentions_local(&expression, *id)
            {
                definitions.insert(*id, expression);
            }
        }

        // 第一遍没定下来的多次赋值再看一遍（到不动点），只合并 metadata 侧的不变值。
        let mut unsettled: Vec<(i32, Vec<Arc<SemanticExpression>>)> = assigns
            .iter()
            .filter(|(id, values)| {
                values.len() >= 2
                    && !definitions.contains_key(*id)
                    && !by_ref.contains(*id)
                    && !partial.contains(*id)
            })
            .map(|(id, values)| (*id, values.clone()))
            .collect();
        let mut changed = true;
        while changed && !unsettled.is_empty() {
            changed = false;
            for index in (0..unsettled.len()).rev() {
                let (id, values) = &unsettled[index];
                let Some(uniform) = Self::try_uniform_modulo_definitions(*id, values, &definitions)
                else {
                    continue;
                };
                if Self::mentions_local(&uniform, *id) {
                    continue;
                }
                definitions.insert(*id, uniform);
                unsettled.remove(index);
                changed = true;
            }
        }

        Self::remove_cyclic_definitions(&mut definitions);
        definitions
    }

    /// 用迭代 Tarjan 强连通分量剔除定义图里所有长度 ≥ 2 的互指环（以及残余自环）。
    fn remove_cyclic_definitions(definitions: &mut Definitions) {
        while definitions.len() >= 2 {
            let mut adjacency: IndexMap<i32, Vec<i32>> = IndexMap::new();
            for (id, expr) in definitions.iter() {
                let mut deps: Vec<i32> = Vec::new();
                SemanticExpressionWalk::for_each(Some(expr), &mut |node| {
                    if let SemanticExpressionKind::Local { id: dep, .. } = &node.kind
                        && definitions.contains_key(dep)
                        && !deps.contains(dep)
                    {
                        deps.push(*dep);
                    }
                });
                if !deps.is_empty() {
                    adjacency.insert(*id, deps);
                }
            }
            if adjacency.is_empty() {
                return;
            }

            let mut next_index: i32 = 0;
            let mut index_of: IndexMap<i32, i32> = IndexMap::new();
            let mut low_link: IndexMap<i32, i32> = IndexMap::new();
            let mut on_stack: IndexSet<i32> = IndexSet::new();
            let mut tarjan_stack: Vec<i32> = Vec::new();
            let mut to_remove: Vec<i32> = Vec::new();
            let mut broke_by_copy = false;
            let mut call_stack: Vec<(i32, Option<Vec<i32>>, usize)> = Vec::new();

            for start in definitions.keys().copied().collect::<Vec<_>>() {
                if index_of.contains_key(&start) {
                    continue;
                }
                index_of.insert(start, next_index);
                low_link.insert(start, next_index);
                next_index += 1;
                tarjan_stack.push(start);
                on_stack.insert(start);
                let neighbors = adjacency.get(&start).cloned();
                call_stack.push((start, neighbors, 0));

                while let Some((node, neighbors, next)) = call_stack.pop() {
                    if let Some(list) = &neighbors
                        && next < list.len()
                    {
                        let neighbor = list[next];
                        call_stack.push((node, neighbors, next + 1));
                        if !index_of.contains_key(&neighbor) {
                            index_of.insert(neighbor, next_index);
                            low_link.insert(neighbor, next_index);
                            next_index += 1;
                            tarjan_stack.push(neighbor);
                            on_stack.insert(neighbor);
                            let next_neighbors = adjacency.get(&neighbor).cloned();
                            call_stack.push((neighbor, next_neighbors, 0));
                        } else if on_stack.contains(&neighbor) {
                            let updated = low_link[&node].min(index_of[&neighbor]);
                            low_link.insert(node, updated);
                        }
                    } else {
                        if low_link[&node] == index_of[&node] {
                            let mut component: Vec<i32> = Vec::new();
                            loop {
                                let member = tarjan_stack.pop().unwrap();
                                on_stack.shift_remove(&member);
                                component.push(member);
                                if member == node {
                                    break;
                                }
                            }
                            if component.len() > 1 {
                                let copies: Vec<i32> = component
                                    .iter()
                                    .copied()
                                    .filter(|member| {
                                        definitions.get(member).is_some_and(|expr| {
                                            matches!(
                                                expr.kind,
                                                SemanticExpressionKind::Local { .. }
                                            )
                                        })
                                    })
                                    .collect();
                                if !copies.is_empty() {
                                    to_remove.extend(copies);
                                    broke_by_copy = true;
                                } else {
                                    to_remove.extend(component);
                                }
                            } else if adjacency
                                .get(&node)
                                .is_some_and(|edges| edges.contains(&node))
                            {
                                to_remove.push(node);
                            }
                        }
                        if let Some(parent) = call_stack.last().map(|(node, _, _)| *node) {
                            let updated = low_link[&parent].min(low_link[&node]);
                            low_link.insert(parent, updated);
                        }
                    }
                }
            }

            if to_remove.is_empty() {
                return;
            }
            for id in to_remove {
                definitions.shift_remove(&id);
            }
            if !broke_by_copy {
                return;
            }
        }
    }

    fn try_uniform_modulo_definitions(
        id: i32,
        values: &[Arc<SemanticExpression>],
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut first: Option<Arc<SemanticExpression>> = None;
        for value in values {
            if Self::is_copy_of_itself(value, id, definitions) {
                continue;
            }
            let Some(first_value) = &first else {
                if !Self::is_safe_uniform(value, false)
                    || !Self::is_metadata_invariant(value, definitions)
                {
                    return None;
                }
                first = Some(value.clone());
                continue;
            };
            if !Self::same_shape(first_value, value, Some(definitions), 0)
                && !(Self::this_offset(first_value, definitions).is_some()
                    && Self::this_offset(first_value, definitions)
                        == Self::this_offset(value, definitions))
            {
                return None;
            }
        }
        let first = first?;
        Some(Self::with_metadata_base(&first, definitions))
    }

    fn with_metadata_base(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            let basis = Arc::new(arguments[0].clone());
            let expanded = Self::expand(&basis, definitions);
            if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &expanded.kind
                && Self::is_metadata_entity(&expanded)
            {
                let mut new_arguments: Vec<SemanticExpression> = vec![(*expanded).clone()];
                new_arguments.extend(arguments[1..].iter().cloned());
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                    ..
                } = &expression.kind
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(new_arguments),
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
        }
        expression.clone()
    }

    fn is_metadata_entity(intrinsic: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        {
            return name.as_ref().starts_with("metadata.")
                || (name.as_ref() == "runtime.methodinfo" && arguments.is_empty());
        }
        false
    }

    fn this_offset(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> Option<i64> {
        let expanded = Self::expand(expression, definitions);
        let (basis, offset): (Arc<SemanticExpression>, Arc<SemanticExpression>) =
            match &expanded.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "arm64.address_writeback"
                ) && arguments.len() == 2 =>
                {
                    (
                        Arc::new(arguments[0].clone()),
                        Arc::new(arguments[1].clone()),
                    )
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => (left.clone(), right.clone()),
                _ => return None,
            };
        if Self::is_this_offset(&basis, &offset)
            && let Some(forward) = SemanticConstants::try_int64(&offset)
        {
            return Some(forward);
        }
        if Self::is_this_offset(&offset, &basis)
            && let Some(backward) = SemanticConstants::try_int64(&basis)
        {
            return Some(backward);
        }
        None
    }

    fn is_metadata_invariant(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let expanded = Self::expand(expression, definitions);
        match &expanded.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if name.as_ref().starts_with("metadata.") {
                    return true;
                }
                if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() {
                    return true;
                }
                if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "arm64.address_writeback"
                ) && arguments.len() == 2
                {
                    return Self::is_this_offset(&arguments[0], &arguments[1])
                        || Self::is_this_offset(&arguments[1], &arguments[0]);
                }
                if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() >= 2
                    && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
                {
                    let basis = Self::expand(&Arc::new(arguments[0].clone()), definitions);
                    return matches!(basis.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                        && (Self::is_metadata_entity(&basis) || ObjectHeaderLoad::is(&basis));
                }
                ObjectHeaderLoad::is(&expanded)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                Self::is_this_offset(left, right) || Self::is_this_offset(right, left)
            }
            _ => false,
        }
    }

    fn is_this_offset(basis: &SemanticExpression, offset: &SemanticExpression) -> bool {
        matches!(
            basis.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && matches!(offset.kind, SemanticExpressionKind::Constant { .. })
    }

    fn expand(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(next) = definitions.get(id)
            {
                current = next.clone();
            } else {
                break;
            }
        }
        current
    }

    fn is_copy_of_itself(
        value: &Arc<SemanticExpression>,
        id: i32,
        definitions: &Definitions,
    ) -> bool {
        let mut current = value.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind else {
                break;
            };
            if *local_id == id {
                return true;
            }
            let Some(next) = definitions.get(local_id) else {
                return false;
            };
            current = next.clone();
        }
        false
    }

    /// 作 byref 实参交给调用的局部：被调方可以经这个引用改写它。
    pub fn by_ref_arguments(
        method: &SemanticMethod,
        reachable: Option<&IndexSet<i32>>,
    ) -> IndexSet<i32> {
        let addresses = Self::address_locals(method);
        let interior = Self::interior_address_locals(method);
        let mut written: IndexSet<i32> = IndexSet::new();
        for block in method.blocks.iter() {
            if reachable.is_some_and(|set| !set.contains(&block.id)) {
                continue;
            }
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                    && let SemanticExpressionKind::Local { id: aliased_id, .. } = &value.kind
                    && !matches!(
                        value.ty,
                        TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. }
                    )
                    && !addresses.contains(aliased_id)
                    && !interior.contains(aliased_id)
                {
                    written.insert(*aliased_id);
                }

                SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                    match &expr.kind {
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for index in 0..arguments.len().min(parameter_types.len()) {
                                if let TypeConstraint::ManagedByRef {
                                    ty: referent,
                                    direction,
                                    ..
                                } = &parameter_types[index]
                                    && let SemanticExpressionKind::Local { id: arg_id, .. } =
                                        &arguments[index].kind
                                    && Self::is_referenced_variable(
                                        &arguments[index],
                                        *direction,
                                        referent.as_ref(),
                                    )
                                    && !(addresses.contains(arg_id)
                                        && !Self::holds_referent(
                                            &arguments[index],
                                            referent.as_ref(),
                                        ))
                                    && !interior.contains(arg_id)
                                {
                                    written.insert(*arg_id);
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for index in 0..arguments.len().min(parameter_types.len()) {
                                if let TypeConstraint::ManagedByRef {
                                    ty: referent,
                                    direction,
                                    ..
                                } = &parameter_types[index]
                                    && let SemanticExpressionKind::Local { id: arg_id, .. } =
                                        &arguments[index].kind
                                    && Self::is_referenced_variable(
                                        &arguments[index],
                                        *direction,
                                        referent.as_ref(),
                                    )
                                    && !(addresses.contains(arg_id)
                                        && !Self::holds_referent(
                                            &arguments[index],
                                            referent.as_ref(),
                                        ))
                                    && !interior.contains(arg_id)
                                {
                                    written.insert(*arg_id);
                                }
                            }
                        }
                        SemanticExpressionKind::AddressOf { target } => match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                written.insert(*id);
                            }
                            SemanticExpressionKind::Field { .. } => {
                                let root = Self::field_root(target);
                                if matches!(root.ty, TypeConstraint::ManagedValue { .. })
                                    && let SemanticExpressionKind::Local { id, .. } = &root.kind
                                {
                                    written.insert(*id);
                                }
                            }
                            _ => {}
                        },
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                        {
                            match &operand.kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    written.insert(*id);
                                }
                                SemanticExpressionKind::Field { .. } => {
                                    let root = Self::field_root(operand);
                                    if matches!(root.ty, TypeConstraint::ManagedValue { .. })
                                        && let SemanticExpressionKind::Local { id, .. } = &root.kind
                                    {
                                        written.insert(*id);
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                });
            }
        }
        written
    }

    /// 被按部分写过的值类型局部：字段赋值、以它为基址的写、非只读值类型实例调用。
    pub fn partially_written(
        method: &SemanticMethod,
        reachable: Option<&IndexSet<i32>>,
    ) -> IndexSet<i32> {
        let mut written: IndexSet<i32> = IndexSet::new();
        for block in method.blocks.iter() {
            if reachable.is_some_and(|set| !set.contains(&block.id)) {
                continue;
            }
            for statement in block.statements.iter() {
                let root: Option<&SemanticExpression> = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
                    {
                        Some(Self::field_root(target))
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. }
                        if arguments.len() >= 2 =>
                    {
                        if SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                            && arguments.len() >= 3
                        {
                            Some(&arguments[arguments.len() - 2])
                        } else {
                            Some(&arguments[arguments.len() - 1])
                        }
                    }
                    _ => None,
                };
                if let Some(root) = root
                    && matches!(root.ty, TypeConstraint::ManagedValue { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &root.kind
                {
                    written.insert(*id);
                }

                SemanticExpressionWalk::for_each_statement(statement, &mut |call| {
                    let SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        inlined_accessor,
                        ..
                    } = &call.kind
                    else {
                        return;
                    };
                    if *inlined_accessor == InlinedAccessorKind::Getter {
                        return;
                    }
                    let recv_root: &SemanticExpression =
                        if matches!(receiver.kind, SemanticExpressionKind::Field { .. }) {
                            Self::field_root(receiver)
                        } else {
                            receiver.as_ref()
                        };
                    if matches!(recv_root.ty, TypeConstraint::ManagedValue { .. })
                        && let SemanticExpressionKind::Local { id, .. } = &recv_root.kind
                    {
                        let is_standalone = matches!(
                            &statement.kind,
                            SemanticStatementKind::Expression { value }
                                if std::ptr::eq(value.as_ref(), call)
                        );
                        if is_standalone || !Self::is_known_read_only_value_query(call) {
                            written.insert(*id);
                        }
                    }
                });
            }
        }
        written
    }

    fn is_known_read_only_value_query(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name = method
            .as_ref()
            .map(|method| method.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        name.starts_with("get_")
            || matches!(
                name,
                "GetValueOrDefault"
                    | "Equals"
                    | "GetHashCode"
                    | "ToString"
                    | "CompareTo"
                    | "GetType"
                    | "GetTypeCode"
            )
    }

    fn field_root(field: &SemanticExpression) -> &SemanticExpression {
        let mut current = field;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            current = receiver;
        }
        current
    }

    fn address_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut addresses: IndexSet<i32> = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let hit = match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                    matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                        || matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                        && matches!(right.ty, TypeConstraint::ManagedReference { .. }))
                        || (matches!(right.kind, SemanticExpressionKind::Constant { .. })
                            && matches!(left.ty, TypeConstraint::ManagedReference { .. }))
                }
                _ => false,
            };
            if hit && let SemanticExpressionKind::Local { id, .. } = &target.kind {
                addresses.insert(*id);
            }
        }
        addresses
    }

    fn interior_address_locals(method: &SemanticMethod) -> IndexSet<i32> {
        fn is_object_address(expression: &SemanticExpression) -> bool {
            matches!(
                expression.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
            )
        }
        let mut interior: IndexSet<i32> = IndexSet::new();
        let mut other: IndexSet<i32> = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let pair: Option<(&SemanticExpression, &SemanticExpression)> = match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                    Some((&arguments[0], &arguments[1]))
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => Some((left, right)),
                _ => None,
            };
            let into = pair.is_some_and(|(left, right)| {
                (SemanticConstants::try_int64(left)
                    .is_some_and(|offset| offset != 0 && is_object_address(right)))
                    || (SemanticConstants::try_int64(right)
                        .is_some_and(|offset| offset != 0 && is_object_address(left)))
            });
            if into {
                interior.insert(*id);
            } else {
                other.insert(*id);
            }
        }
        interior.retain(|id| !other.contains(id));
        interior
    }

    fn holds_referent(argument: &SemanticExpression, referent: Option<&TypeKey>) -> bool {
        let Some(referent) = referent else {
            return true;
        };
        match &argument.ty {
            TypeConstraint::ManagedReference { ty: Some(held), .. } => {
                TypeKey::same_definition(held, referent)
            }
            TypeConstraint::ManagedValue { ty: held, .. } => {
                TypeKey::same_definition(held, referent)
            }
            _ => true,
        }
    }

    fn is_referenced_variable(
        argument: &SemanticExpression,
        _direction: ByRefDirection,
        referent: Option<&TypeKey>,
    ) -> bool {
        match &argument.ty {
            TypeConstraint::ManagedValue { .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. } => true,
            TypeConstraint::Integer { width, .. } if *width < 64 => true,
            TypeConstraint::Integer { .. } => referent.is_some_and(|referent| {
                referent.namespace.as_ref() == "System"
                    && matches!(
                        referent.name.as_ref(),
                        "Int64" | "UInt64" | "IntPtr" | "UIntPtr"
                    )
            }),
            _ => false,
        }
    }

    /// 在 `Collect` 之上，把「代入单赋值拷贝之后同形」的汇合局部也收进来。
    pub fn collect_seeing_through_copies(method: &SemanticMethod) -> Definitions {
        let mut definitions = Self::collect(method);
        let mut assigns: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in method.blocks.iter() {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                assigns.entry(*id).or_default().push(value.clone());
            }
        }
        let mut pending: Vec<(i32, Vec<Arc<SemanticExpression>>)> = assigns
            .into_iter()
            .filter(|(id, values)| !definitions.contains_key(id) && values.len() >= 2)
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for index in (0..pending.len()).rev() {
                let (id, values) = &pending[index];
                let Some(expression) = Self::try_uniform_after_deref(values, &definitions) else {
                    continue;
                };
                if Self::mentions_local(&expression, *id) {
                    continue;
                }
                definitions.insert(*id, expression);
                pending.remove(index);
                changed = true;
            }
        }
        Self::remove_cyclic_definitions(&mut definitions);
        definitions
    }

    /// 定义式里又读了被定义的局部：那是递推，不是可代入的定义。
    pub fn is_recurrence(id: i32, value: &SemanticExpression) -> bool {
        Self::mentions_local(&Arc::new(value.clone()), id)
    }

    /// 只补缺失的局部，不覆盖片段内的赋值。
    pub fn add_missing(definitions: &mut Definitions, reaching: Option<&Definitions>) {
        let Some(reaching) = reaching else {
            return;
        };
        for (id, value) in reaching.iter() {
            definitions.entry(*id).or_insert_with(|| value.clone());
        }
    }

    fn try_uniform(values: &[Arc<SemanticExpression>]) -> Option<Arc<SemanticExpression>> {
        let first = values.first()?;
        if !Self::is_safe_uniform(first, false) {
            return None;
        }
        for value in &values[1..] {
            if !Self::same_shape(first, value, None, 0) {
                return None;
            }
        }
        Some(first.clone())
    }

    fn try_uniform_after_deref(
        values: &[Arc<SemanticExpression>],
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let first = values.first()?;
        let expression = Self::same_load(&Self::deref(first, definitions), definitions);
        if !Self::is_safe_uniform(&expression, true) {
            return None;
        }
        for value in &values[1..] {
            let derefed = Self::deref(value, definitions);
            if !Self::same_shape(
                &expression,
                &Self::same_load(&derefed, definitions),
                None,
                0,
            ) {
                return None;
            }
        }
        Some(expression)
    }

    fn same_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
        } = &expression.kind
        else {
            return expression.clone();
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || arguments.is_empty()
            || arguments.len() > 2
            || (arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]).is_none())
        {
            return expression.clone();
        }
        let mut offset: i64 = if arguments.len() == 2 {
            SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
        } else {
            0
        };
        let mut basis = Arc::new(arguments[0].clone());
        let derefed_basis = Self::deref(&basis, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &derefed_basis.kind
            && inner_name.as_ref() == "arm64.address_writeback"
            && inner_args.len() == 2
            && let Some(step) = SemanticConstants::try_int64(&inner_args[1])
        {
            basis = Arc::new(inner_args[0].clone());
            offset += step;
        } else if arguments.len() == 1 {
            return expression.clone();
        }
        let constant = SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I64(offset),
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            expression.evidence.clone(),
        );
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(vec![(*basis).clone(), constant]),
                access: access.clone(),
                is_slot_address: *is_slot_address,
                access_width: *access_width,
                structure_return: structure_return.clone(),
                calls_resolved_method: *calls_resolved_method,
                float_registers: float_registers.clone(),
                argument_registers: argument_registers.clone(),
                usage_method: usage_method.clone(),
                usage_field: usage_field.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn is_safe_uniform(expression: &Arc<SemanticExpression>, copies: bool) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_safe_uniform(left, copies) && Self::is_safe_uniform(right, copies)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_safe_uniform(operand, copies),
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_none_or(|receiver| Self::is_safe_uniform(receiver, copies)),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_safe_uniform(array, copies)
                    && Self::is_safe_uniform(index, copies)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::is_safe_uniform(second, copies))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if matches!(
                    name.as_ref(),
                    "load.unknown"
                        | "load.compound"
                        | "load.compound_part"
                        | "insert.compound_part"
                        | "ptr.add"
                        | "arm64.add"
                        | "arm64.address_writeback"
                        | "arm64.store_writeback"
                ) || name.as_ref() == REGISTER_LANES_LOAD
                {
                    return arguments
                        .iter()
                        .all(|item| Self::is_safe_uniform(&Arc::new(item.clone()), copies));
                }
                if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() {
                    return true;
                }
                if name.as_ref().starts_with("metadata.")
                    || (copies
                        && (name.as_ref().starts_with("typeof:")
                            || name.as_ref().starts_with("runtime.methodinfo")))
                {
                    return arguments
                        .iter()
                        .all(|item| Self::is_safe_uniform(&Arc::new(item.clone()), copies));
                }
                false
            }
            _ => false,
        }
    }

    fn mentions_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        SemanticExpressionWalk::any(Some(expression), &mut |item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        })
    }

    fn same_shape(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: Option<&Definitions>,
        depth: i32,
    ) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }
        if let Some(definitions) = definitions
            && depth < 8
            && !(matches!(&left.kind, SemanticExpressionKind::Local { id: a, .. } if matches!(&right.kind, SemanticExpressionKind::Local { id: b, .. } if a == b)))
        {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && let Some(definition) = definitions.get(id)
            {
                return Self::same_shape(definition, right, Some(definitions), depth + 1);
            }
            if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && let Some(definition) = definitions.get(id)
            {
                return Self::same_shape(left, definition, Some(definitions), depth + 1);
            }
        }
        Self::same_shape_node(left, right, definitions, depth)
    }

    fn same_shape_node(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: Option<&Definitions>,
        depth: i32,
    ) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => match (a, b) {
                // 与 `format!("{:?}")` 等价的比较：浮点按位（NaN 彼此相等），其余按值。
                (ConstValue::F32(x), ConstValue::F32(y)) => {
                    (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits()
                }
                (ConstValue::F64(x), ConstValue::F64(y)) => {
                    (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits()
                }
                _ => a == b,
            },
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => {
                oa == ob
                    && Self::same_shape(la, lb, definitions, depth)
                    && Self::same_shape(ra, rb, definitions, depth)
            }
            (
                SemanticExpressionKind::Unary {
                    operator: oa,
                    operand: pa,
                },
                SemanticExpressionKind::Unary {
                    operator: ob,
                    operand: pb,
                },
            ) => oa == ob && Self::same_shape(pa, pb, definitions, depth),
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(la), Some(lb)) => Self::same_shape(la, lb, definitions, depth),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                Self::same_shape(aa, ab, definitions, depth)
                    && Self::same_shape(ia, ib, definitions, depth)
                    && match (sa, sb) {
                        (None, None) => true,
                        (Some(la), Some(lb)) => Self::same_shape(la, lb, definitions, depth),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: metadata_name,
                    arguments: args_a,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: name_b,
                    arguments: args_b,
                    ..
                },
            ) => {
                if metadata_name.as_ref().starts_with("metadata.")
                    && metadata_name.as_ref().contains(':')
                    && metadata_name == name_b
                {
                    return Self::names_unique_entity(metadata_name)
                        || Self::same_usage_slot(left, right, definitions, depth);
                }
                metadata_name == name_b
                    && args_a.len() == args_b.len()
                    && args_a
                        .iter()
                        .zip(args_b.iter())
                        .all(|(a, b)| Self::same_shape(a, b, definitions, depth))
            }
            _ => false,
        }
    }

    fn names_unique_entity(name: &str) -> bool {
        (name.starts_with("metadata.type:") && !name.contains('`'))
            || name.starts_with("metadata.stringliteral:")
    }

    fn same_usage_slot(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: Option<&Definitions>,
        depth: i32,
    ) -> bool {
        fn innermost(expression: &SemanticExpression) -> &SemanticExpression {
            let mut current = expression;
            loop {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &current.kind
                else {
                    return current;
                };
                if arguments.len() == 1
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name: inner_name, ..
                    } = &arguments[0].kind
                    && inner_name == name
                {
                    current = &arguments[0];
                } else {
                    return current;
                }
            }
        }
        let left = innermost(left);
        let right = innermost(right);
        let (
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args_a, ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args_b, ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        args_a.len() == args_b.len()
            && args_a
                .iter()
                .zip(args_b.iter())
                .all(|(a, b)| Self::same_shape(a, b, definitions, depth))
    }

    /// 忽略 Evidence / 类型宽度，只比运算符、局部号、常量。
    pub fn structurally_equal(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> bool {
        Self::structurally_equal_ref(left, right)
    }

    /// 借用版结构相等：不克隆两侧表达式。
    pub fn structurally_equal_ref(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        Self::same_shape(left, right, None, 0)
    }

    /// 顺着定义把局部换成它记的那个表达式。
    pub fn deref(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut visited: IndexSet<i32> = IndexSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !visited.insert(*id) {
                break;
            }
            let Some(definition) = definitions.get(id) else {
                break;
            };
            current = definition.clone();
        }
        current
    }

    /// 在 `block` 第 `statement_index` 句处的到达定义。
    pub fn reaching(
        expression: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        reachable: Option<&IndexSet<i32>>,
    ) -> Arc<SemanticExpression> {
        C_DEFS_REACHING.time(|| {
            Self::reaching_inner(expression, method, block, statement_index, reachable)
        })
    }

    fn reaching_inner(
        expression: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        block: &SemanticBlock,
        statement_index: usize,
        reachable: Option<&IndexSet<i32>>,
    ) -> Arc<SemanticExpression> {
        if let Some(set) = reachable {
            let snapshot = Self::snapshot(method);
            let predecessors = Self::statement_predecessors(method, set);
            return Self::reaching_in(
                expression,
                block,
                statement_index,
                &snapshot.1,
                set,
                &predecessors,
                &snapshot.3,
            );
        }
        let snapshot = Self::snapshot(method);
        if !snapshot.0.contains(&block.id) {
            let handler = Self::handler_snapshot(method);
            return Self::reaching_in(
                expression,
                block,
                statement_index,
                &snapshot.1,
                &handler.0,
                &handler.1,
                &snapshot.3,
            );
        }
        Self::reaching_in(
            expression,
            block,
            statement_index,
            &snapshot.1,
            &snapshot.0,
            &snapshot.2,
            &snapshot.3,
        )
    }

    fn reaching_in(
        expression: &Arc<SemanticExpression>,
        block: &SemanticBlock,
        statement_index: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        reachable: &IndexSet<i32>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        assignments: &AssignmentIndex,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut seen: smallvec::SmallVec<[i32; 8]> = smallvec::SmallVec::new();
        let mut site_block_id = block.id;
        let mut site_index = statement_index;
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if seen.contains(id) {
                break;
            }
            seen.push(*id);
            let Some(found) = Self::try_reaching_assign(
                *id,
                site_block_id,
                site_index,
                blocks,
                reachable,
                predecessors,
                assignments,
            ) else {
                break;
            };
            current = found.0;
            site_block_id = found.1;
            site_index = found.2;
        }
        current
    }

    fn try_reaching_assign(
        local_id: i32,
        block_id: i32,
        statement_index: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        reachable: &IndexSet<i32>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        assignments: &AssignmentIndex,
    ) -> Option<(Arc<SemanticExpression>, i32, usize)> {
        let mut current_id = block_id;
        let mut end = statement_index;
        let mut walked: smallvec::SmallVec<[i32; 8]> = smallvec::SmallVec::new();
        loop {
            if walked.contains(&current_id) {
                return None;
            }
            walked.push(current_id);
            let current = blocks.get(&current_id)?;
            let limit = end.min(current.statements.len());
            let found_index = match assignments
                .get(&current_id)
                .and_then(|by_local| by_local.get(&local_id))
            {
                Some(indices) => {
                    let position = indices.partition_point(|index| *index < limit);
                    if position == 0 {
                        None
                    } else {
                        Some(indices[position - 1])
                    }
                }
                None => (0..limit).rev().find(|index| {
                    matches!(
                        &current.statements[*index].kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    )
                }),
            };
            if let Some(index) = found_index
                && let SemanticStatementKind::Assign { target, value } =
                    &current.statements[index].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                return Some((value.clone(), current_id, index));
            }
            let preds = predecessors.get(&current_id)?;
            let mut incoming: Option<i32> = None;
            for pred in preds.iter().copied() {
                if !reachable.contains(&pred) {
                    continue;
                }
                match incoming {
                    None => incoming = Some(pred),
                    Some(existing) if existing == pred => {}
                    Some(_) => return None,
                }
            }
            let previous = blocks.get(&incoming?)?;
            current_id = previous.id;
            end = previous.statements.len();
        }
    }

    fn snapshot(
        method: &SemanticMethod,
    ) -> std::rc::Rc<(
        IndexSet<i32>,
        IndexMap<i32, SemanticBlock>,
        IndexMap<i32, Vec<i32>>,
        AssignmentIndex,
    )> {
        let key = snapshot_key(method);
        let count = method.blocks.len() as i32;
        let cached = with_snapshot_entry(key, |entry| {
            if entry.reaching_block_count != count {
                let reachable = SemanticReachability::assignment_reachable(method);
                let blocks: IndexMap<i32, SemanticBlock> = method
                    .blocks
                    .iter()
                    .map(|item| (item.id, item.clone()))
                    .collect();
                let predecessors = Self::statement_predecessors(method, &reachable);
                let mut assignments: AssignmentIndex = IndexMap::new();
                for block in blocks.values() {
                    let mut by_local: IndexMap<i32, Vec<usize>> = IndexMap::new();
                    for (index, statement) in block.statements.iter().enumerate() {
                        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        {
                            by_local.entry(*id).or_default().push(index);
                        }
                    }
                    if !by_local.is_empty() {
                        assignments.insert(block.id, by_local);
                    }
                }
                entry.reaching =
                    Some(std::rc::Rc::new((reachable, blocks, predecessors, assignments)));
                entry.reaching_block_count = count;
            }
            entry.reaching.clone()
        });
        cached.expect("snapshot just built")
    }

    fn handler_snapshot(
        method: &SemanticMethod,
    ) -> std::rc::Rc<(IndexSet<i32>, IndexMap<i32, Vec<i32>>)> {
        let key = snapshot_key(method);
        let count = method.blocks.len() as i32;
        let cached = with_snapshot_entry(key, |entry| {
            if entry.handler_block_count != count {
                let reachable = SemanticReachability::with_handlers(method);
                let predecessors = Self::statement_predecessors(method, &reachable);
                entry.handler = Some(std::rc::Rc::new((reachable, predecessors)));
                entry.handler_block_count = count;
            }
            entry.handler.clone()
        });
        cached.expect("handler snapshot just built")
    }

    fn statement_predecessors(
        method: &SemanticMethod,
        reachable: &IndexSet<i32>,
    ) -> IndexMap<i32, Vec<i32>> {
        let mut incoming: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in method.blocks.iter() {
            if !reachable.contains(&block.id) {
                continue;
            }
            for successor in SemanticReachability::statement_successors(block) {
                incoming.entry(successor).or_default().push(block.id);
            }
        }
        incoming
    }
}

/// 先查 `local`（块内到达定义、块内常量），再查全方法单赋值定义的只读视图。
pub struct DefinitionOverlay<'a> {
    local: &'a Definitions,
    global: &'a Definitions,
}

impl<'a> DefinitionOverlay<'a> {
    pub fn new(local: &'a Definitions, global: &'a Definitions) -> Self {
        Self { local, global }
    }

    pub fn get(&self, key: i32) -> Option<&Arc<SemanticExpression>> {
        self.local.get(&key).or_else(|| self.global.get(&key))
    }

    pub fn contains_key(&self, key: i32) -> bool {
        self.local.contains_key(&key) || self.global.contains_key(&key)
    }

    pub fn keys(&self) -> Vec<i32> {
        let mut keys: Vec<i32> = self.local.keys().copied().collect();
        for key in self.global.keys() {
            if !keys.contains(key) {
                keys.push(*key);
            }
        }
        keys
    }

    pub fn len(&self) -> usize {
        self.keys().len()
    }

    pub fn is_empty(&self) -> bool {
        self.local.is_empty() && self.global.is_empty()
    }
}

// 队列仅供 Reachability 内部使用锚点（保持与 C# 队列语义的对应可见性）。
#[allow(dead_code)]
fn _queue_anchor() -> VecDeque<i32> {
    VecDeque::new()
}
