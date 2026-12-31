//! Port of `Khymics.Decompiler/Semantics/StorageAliasFolding.cs` (296 lines).
//!
//! 寄存器里算好的是一处存储的地址：按约定这颗局部就代表那处存储。
//! 在按地址用的位置上把存储代回，代完没人读的定义删掉。
//!
//! NOTE(port): `IL2CPP_TRACE_ALIAS` 诊断分支的 `SemanticDump.Statement` 尚未移植
//! （`semantic_dump.rs` 只有 Type），该分支改用语句的 Debug 形式（仅诊断文本）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;
use crate::analysis::origins::origin_scope::OriginScope;

pub struct StorageAliasFolding;

impl StorageAliasFolding {
    pub fn apply(method: SemanticMethod, address_locals: &IndexSet<i32>) -> SemanticMethod {
        let aliases = Self::aliases(&method, address_locals);
        if aliases.is_empty() {
            return method;
        }

        let stability = SemanticValueStability::new(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                if let SemanticStatementKind::Assign { target, .. } = &statements[index].kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && aliases.contains_key(id)
                {
                    continue;
                }
                let at = index as i32;
                let next = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|expression: Arc<SemanticExpression>| match &expression.kind {
                        SemanticExpressionKind::Call { .. } => {
                            Self::bind(expression.clone(), &aliases, &stability, block.id, at)
                        }
                        SemanticExpressionKind::Field {
                            is_static: false,
                            receiver: Some(receiver),
                            ..
                        } => match Self::storage(receiver, &aliases, &stability, block.id, at, 0) {
                            Some(storage) => Arc::new(match &expression.kind {
                                SemanticExpressionKind::Field { key, is_static, .. } => {
                                    SemanticExpression::new(
                                        SemanticExpressionKind::Field {
                                            key: key.clone(),
                                            receiver: Some(storage),
                                            is_static: *is_static,
                                        },
                                        expression.ty.clone(),
                                        expression.evidence.clone(),
                                    )
                                }
                                _ => (*expression).clone(),
                            }),
                            None => expression,
                        },
                        _ => expression,
                    },
                    false,
                );
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
            }
            if changed {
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

        if rewritten.is_empty() {
            return method;
        }

        let mut result = SemanticReachability::keep_reachable(&method, &rewritten);
        // 代完之后没人读的地址定义删掉：删到不动为止。
        for _round in 0..aliases.len() {
            let mut read: HashSet<i32> = HashSet::new();
            for statement in result.blocks.iter().flat_map(|b| b.statements.iter()) {
                let expressions = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        SemanticExpressionWalk::all(Some(value))
                    }
                    _ => SemanticExpressionWalk::all_statement(statement),
                };
                for expression in expressions {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        read.insert(*id);
                    }
                }
            }
            let mut dropped: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &result.blocks {
                let kept: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter(|statement| match &statement.kind {
                        SemanticStatementKind::Assign { target, .. } => match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                !aliases.contains_key(id) || read.contains(id)
                            }
                            _ => true,
                        },
                        _ => true,
                    })
                    .cloned()
                    .collect();
                if kept.len() != block.statements.len() {
                    dropped.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(kept),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
            }
            if dropped.is_empty() {
                break;
            }
            result = SemanticReachability::keep_reachable(&result, &dropped);
        }

        result
    }

    fn storage(
        operand: &SemanticExpression,
        aliases: &HashMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        at: i32,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
            return None;
        };
        let storage = aliases.get(id)?;
        if !stability.is_address_unchanged_since_assigned(*id, storage, block_id, at) {
            return None;
        }
        // 存储自己的接收者也是一颗地址局部：一路代到底。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(inner),
            is_static,
        } = &storage.kind
            && let Some(outer) = Self::storage(inner, aliases, stability, block_id, at, depth + 1)
        {
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(outer),
                    is_static: *is_static,
                },
                storage.ty.clone(),
                storage.evidence.clone(),
            )));
        }
        Some(storage.clone())
    }

    /// 调用里按地址用的位置：值类型实例方法的接收者、声明成按引用的形参上的实参。
    fn bind(
        call: Arc<SemanticExpression>,
        aliases: &HashMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        at: i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return call;
        };
        let mut new_receiver = receiver.clone();
        if let Some(receiver_expr) = receiver
            && matches!(receiver_expr.ty, TypeConstraint::ManagedValue { .. })
            && let Some(aliased) = Self::storage(receiver_expr, aliases, stability, block_id, at, 0)
        {
            new_receiver = Some(aliased);
        }
        let mut new_arguments: Option<Vec<SemanticExpression>> = None;
        if !parameter_types.is_empty() {
            let limit = arguments.len().min(parameter_types.len());
            for index in 0..limit {
                if matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                    && let Some(passed) =
                        Self::storage(&arguments[index], aliases, stability, block_id, at, 0)
                {
                    new_arguments.get_or_insert_with(|| arguments.to_vec())[index] =
                        (*passed).clone();
                }
            }
        }

        let receiver_unchanged = new_receiver
            .as_ref()
            .map(|r| receiver.as_ref().is_some_and(|o| Arc::ptr_eq(r, o)))
            .unwrap_or(receiver.is_none());
        let arguments_unchanged = new_arguments.is_none();
        if receiver_unchanged && arguments_unchanged {
            return call;
        }
        let SemanticExpressionKind::Call {
            method,
            display_name,
            dispatch,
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
            ..
        } = &call.kind
        else {
            return call;
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: new_receiver,
                arguments: Arc::from(new_arguments.unwrap_or_else(|| arguments.to_vec())),
                dispatch: *dispatch,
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
            },
            call.ty.clone(),
            call.evidence.clone(),
        ))
    }

    /// 整个方法里只赋过一次、赋的是一处存储的地址局部。
    fn aliases(
        method: &SemanticMethod,
        address_locals: &IndexSet<i32>,
    ) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut assigned: HashMap<i32, (usize, Arc<SemanticExpression>)> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && address_locals.contains(id)
            {
                let entry = assigned.entry(*id).or_insert((0, value.clone()));
                entry.0 += 1;
                entry.1 = value.clone();
            }
            // lambda / 局部函数体里给外层局部赋值也是一次定义（按引用捕获）。
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
                    for inner in expression.body_statements() {
                        if let SemanticStatementKind::Assign { target, value } = &inner.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && address_locals.contains(id)
                        {
                            let entry = assigned.entry(*id).or_insert((0, value.clone()));
                            entry.0 += 1;
                            entry.1 = value.clone();
                        }
                    }
                }
            }
        }

        assigned
            .into_iter()
            .filter(|(key, (count, value))| {
                *count == 1
                    && matches!(
                        value.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
                    && Self::address_from_registers(value)
                    && !SemanticExpressionWalk::all(Some(value)).iter().any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if id == key)
                    })
            })
            .map(|(id, (_, value))| (id, value))
            .collect()
    }

    /// 存储的地址只由寄存器里的值决定。
    fn address_from_registers(storage: &SemanticExpression) -> bool {
        match &storage.kind {
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            ) =>
            {
                matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && Self::address_from_registers(receiver)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_register_value(receiver),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_register_value(array)
                    && Self::is_register_value(index)
                    && second.as_ref().is_none_or(|s| Self::is_register_value(s))
            }
            _ => false,
        }
    }

    fn is_register_value(value: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                )
            })
    }

    /// 经来源引擎证实为对象/静态存储内部地址的局部：直接用字段路径替换全部使用并删去定义。
    pub fn apply_interior_aliases(method: SemanticMethod) -> (SemanticMethod, i32) {
        if OriginScope::current_types().is_none() {
            return (method, 0);
        }

        let mut assigned: HashMap<i32, i32> = HashMap::new();
        let mut parameters: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *assigned.entry(*id).or_default() += 1;
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        parameters.insert(*index);
                    }
                    _ => {}
                },
                _ => {}
            }
        }

        fn is_stable_storage_path(
            storage: &SemanticExpression,
            assigned_counts: &HashMap<i32, i32>,
            assigned_params: &HashSet<i32>,
        ) -> bool {
            let SemanticExpressionKind::Field {
                receiver,
                is_static,
                ..
            } = &storage.kind
            else {
                return false;
            };
            if *is_static {
                return true;
            }
            match receiver.as_deref().map(|r| &r.kind) {
                Some(SemanticExpressionKind::Parameter { index, .. }) => {
                    !assigned_params.contains(index)
                }
                Some(SemanticExpressionKind::Local { id, .. }) => {
                    assigned_counts.get(id).copied().unwrap_or(0) <= 1
                }
                Some(field @ SemanticExpressionKind::Field { .. }) => {
                    // 内嵌值类型字段：接收者须是 ManagedValue 且路径稳定。
                    let receiver_expr = receiver.as_deref().unwrap();
                    matches!(receiver_expr.ty, TypeConstraint::ManagedValue { .. })
                        && is_stable_storage_path(receiver_expr, assigned_counts, assigned_params)
                        && matches!(field, SemanticExpressionKind::Field { .. })
                }
                _ => false,
            }
        }

        let trace = crate::cached_env!("IL2CPP_TRACE_ALIAS") == Some("1");
        let mut aliases: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: alias_id, .. } = &target.kind
                && matches!(value.kind, SemanticExpressionKind::Field { .. })
            {
                if trace && let Some(interior) = OriginScope::is_interior_address(target) {
                    eprintln!(
                        "[alias] {} {:?} 赋值次数={} 内部地址={:?}（{:?}） 稳定路径={}",
                        method.method.name,
                        statement.kind,
                        assigned.get(alias_id).copied().unwrap_or(0),
                        interior,
                        OriginScope::describe_address(target),
                        is_stable_storage_path(value, &assigned, &parameters),
                    );
                }
                if assigned.get(alias_id).copied().unwrap_or(0) == 1
                    && OriginScope::is_interior_address(target)
                        .is_some_and(|(interior, _)| interior)
                    && is_stable_storage_path(value, &assigned, &parameters)
                {
                    aliases.insert(*alias_id, value.clone());
                }
            }
        }

        if aliases.is_empty() {
            return (method, 0);
        }

        let aliases_ref = &aliases;
        let mut rewritten = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rewritten.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => !aliases.contains_key(id),
                        _ => true,
                    },
                    _ => true,
                })
                .map(|statement| {
                    SemanticExpressionMap::map_statement(statement, &|expression| match &expression
                        .kind
                    {
                        SemanticExpressionKind::Local { id, .. } => {
                            aliases_ref.get(id).cloned().unwrap_or(expression)
                        }
                        _ => expression,
                    })
                })
                .collect();
            rewritten.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        rewritten.copy_metadata_from(&method, true);

        let count = aliases.len() as i32;
        (rewritten, count)
    }
}
