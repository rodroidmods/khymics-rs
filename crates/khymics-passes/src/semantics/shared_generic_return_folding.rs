//! Port of `Khymics.Decompiler/Semantics/SharedGenericReturnFolding.cs`.
//!
//! 完整泛型共享的本机函数是 `void`，结果写在隐藏的 `il2cppRetVal` 里，
//! 末尾 `memcpy(il2cppRetVal, temp, sizeof(T))`。降层把缓冲绑成
//! `runtime.shared_return`；Invoker 折出来的调用若带着同一块
//! `Call.StructureReturn`，这次拷贝就是 `return call()`。
//!
//! NOTE(port): C# 以引用等价（`ReferenceEqualityComparer`）追踪 Call 节点；Rust 侧
//! 以 `Arc` 指针身份近似（语句根表达式的 `Arc` 在 walk 中保持同一分配，嵌套副本
//! 身份不保持——与 C# 引用图最接近的等价）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Clone, Debug)]
pub struct SharedGenericReturnFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl SharedGenericReturnFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

struct ReturnSite {
    block_id: i32,
    index: usize,
    call: Arc<SemanticExpression>,
    adjacent: bool,
}

struct CallHome {
    #[allow(dead_code)]
    block_id: i32,
    #[allow(dead_code)]
    index: usize,
    assigned: Option<Arc<SemanticExpression>>,
}

pub struct SharedGenericReturnFolding;

impl SharedGenericReturnFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SharedGenericReturnFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::SHARED_GENERIC) {
            return SharedGenericReturnFoldingResult {
                method,
                folded: 0,
            };
        }
        let mut result = Self::apply_to_calls(method);
        if let Some(returned) = Self::returned_locals(&result.method) {
            result = SharedGenericReturnFoldingResult::new(returned, result.folded + 1);
        }
        if let Some(materialized) = Self::materialize_value_return_buffer(&result.method, lookup) {
            result = SharedGenericReturnFoldingResult::new(materialized, result.folded + 1);
        }
        result
    }

    /// 返回类型是已知布局的值类型（如 `UniTask<T>` / `Enumerator` / `Nullable<T>`），机器特化把末尾的
    /// `memcpy(il2cppRetVal, &val, sizeof(T))` 展开成定长写之后，隐藏缓冲 `runtime.shared_return` 就是返回值的存储。
    /// 把它物化成一颗返回类型的值类型局部 `retVal`，各处空 `return;` 改成 `return retVal;`。
    fn materialize_value_return_buffer(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticMethod> {
        let lookup = lookup?;
        let return_type = &method.return_type;
        let can_materialize = match return_type {
            TypeConstraint::ManagedValue { ty: return_key, .. } => {
                !(return_key.namespace.as_ref() == "System" && return_key.name.as_ref() == "Void")
                    && lookup
                        .unboxed_instance_size(return_key, Some(&method.method.declaring_type))
                        .is_some_and(|size| size > 0)
            }
            TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedReference {
                ty: Some(open_key), ..
            } => {
                SemanticMethodContext::is_bare_type_parameter(open_key)
                    || FullySharedGenericAbi::is_fully_shared_generic_type(open_key)
            }
            _ => false,
        };
        if !can_materialize {
            return None;
        }

        // 收集所有只存放 runtime.shared_return 的纯拷贝局部。
        let mut assign_counts: HashMap<i32, i32> = HashMap::new();
        let mut single_defs: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut has_shared_return = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assign_counts.entry(*id).or_insert(0) += 1;
                    single_defs.insert(*id, value.clone());
                }
                if !has_shared_return
                    && SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return")
                    })
                {
                    has_shared_return = true;
                }
            }
        }
        if !has_shared_return {
            return None;
        }

        let mut buffer_locals: HashSet<i32> = HashSet::new();
        let mut grew = true;
        while grew {
            grew = false;
            for (id, def) in &single_defs {
                if assign_counts.get(id).copied().unwrap_or(0) != 1 || buffer_locals.contains(id) {
                    continue;
                }
                let is_shared = matches!(&def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return");
                let copies_buffer = matches!(&def.kind, SemanticExpressionKind::Local { id: src, .. } if buffer_locals.contains(src));
                if is_shared || copies_buffer {
                    buffer_locals.insert(*id);
                    grew = true;
                }
            }
        }

        let is_buffer = |expression: &SemanticExpression| -> bool {
            matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return")
                || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if buffer_locals.contains(id))
        };
        let is_buffer_or_offset = |expression: &SemanticExpression| -> bool {
            if is_buffer(expression) {
                return true;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "ptr.add"
                && arguments.len() == 2
            {
                return is_buffer(&arguments[0])
                    && SemanticConstants::try_int64(&arguments[1]).is_some();
            }
            false
        };

        // 只有在至少有一处直接内存写，且所有对缓冲的使用都是写缓冲、偏移写缓冲、拷贝缓冲、或者作为 StructureReturn 时才物化。
        let mut saw_store = false;
        let mut has_void_return = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { value: None }
                ) {
                    has_void_return = true;
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && buffer_locals.contains(id)
                {
                    continue;
                }

                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                {
                    let addr_idx = if name.as_ref() == "store.compound" {
                        2
                    } else {
                        1
                    };
                    if arguments.len() > addr_idx && is_buffer_or_offset(&arguments[addr_idx]) {
                        saw_store = true;
                        // 值操作数本身不能引用缓冲地址
                        for i in 0..addr_idx {
                            let value_arc = Arc::new(arguments[i].clone());
                            if SemanticExpressionWalk::all(Some(&value_arc))
                                .iter()
                                .any(|node| is_buffer(node))
                            {
                                return None;
                            }
                        }
                        continue;
                    }
                }

                // 检查 memcpy / memset 写向缓冲，以及 Call.StructureReturn，以及其它地方是否逃逸
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if !is_buffer(&node) {
                        continue;
                    }
                    let safe_use = Self::is_safe_buffer_use(statement, &node);
                    if safe_use {
                        saw_store = true;
                        continue;
                    }
                    return None;
                }
            }
        }

        if !saw_store || !has_void_return {
            return None;
        }

        let ret_evidence = method
            .blocks
            .first()
            .and_then(|block| block.statements.first())
            .map(|statement| statement.evidence.clone())
            .unwrap_or_default();
        let ret_local = Arc::new(SemanticExpression::local(
            Self::next_local_id(method),
            Some(Arc::from("retVal")),
            return_type.clone(),
            ret_evidence.clone(),
        ));

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> =
                Vec::with_capacity(block.statements.len() + 1);
            if block.id == method.entry_block_id {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: ret_local.clone(),
                        value: Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                name: Arc::from("Default"),
                                arguments: Arc::from(Vec::new()),
                                access: None,
                                is_slot_address: false,
                                access_width: 0,
                                structure_return: None,
                                calls_resolved_method: false,
                                float_registers: Arc::from(Vec::new()),
                                argument_registers: Arc::from(Vec::new()),
                                usage_method: None,
                                usage_field: None,
                            },
                            return_type.clone(),
                            ret_local.evidence.clone(),
                        )),
                    },
                    evidence: ret_local.evidence.clone(),
                });
            }

            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && buffer_locals.contains(id)
                {
                    continue;
                }

                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { value: None }
                ) {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(ret_local.clone()),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    continue;
                }

                statements.push(SemanticExpressionMap::map_statement(
                    statement,
                    &|expression| {
                        if is_buffer(&expression) {
                            ret_local.clone()
                        } else {
                            expression
                        }
                    },
                ));
            }

            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
        }

        Some(SemanticReachability::keep_reachable(method, &rewritten))
    }

    fn is_safe_buffer_use(statement: &SemanticStatement, node: &Arc<SemanticExpression>) -> bool {
        let is_memcpy_dst = |value: &Arc<SemanticExpression>| -> bool {
            matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "call.memcpy" | "memcpy" | "call.memset" | "memset")
                    && !arguments.is_empty()
                    && Self::same_node(&arguments[0], node))
        };
        let is_structure_return = |value: &Arc<SemanticExpression>| -> bool {
            matches!(&value.kind, SemanticExpressionKind::Call { structure_return: Some(sr), .. } if Self::same_node(sr, node))
        };
        match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. } => {
                is_memcpy_dst(value) || is_structure_return(value)
            }
            _ => false,
        }
    }

    fn same_node(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        // 结构等价近似引用等价（walk 副本身份不保持时回退到结构比较）。
        left == right
    }

    /// 不是调用的结果（`Enum.TryParse(s, out T result); return result;`）：`memcpy(il2cppRetVal, &result, sizeof(T))` 之后就返回，就是返回这个值类型局部。
    fn returned_locals(method: &SemanticMethod) -> Option<SemanticMethod> {
        let assignments = SemanticDefinitions::collect(method);
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if block.statements.len() < 2 {
                continue;
            }
            for index in 0..block.statements.len() - 1 {
                let Some(source) =
                    Self::try_memcpy_to_shared_return(&block.statements[index], &assignments)
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { .. } = &source.kind else {
                    continue;
                };
                if !matches!(
                    source.ty,
                    TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::Enum { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::ManagedReference { .. }
                ) {
                    continue;
                }
                let ref_ok = match &source.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(ref_key), ..
                    } => {
                        SemanticMethodContext::is_bare_type_parameter(ref_key)
                            || FullySharedGenericAbi::is_fully_shared_generic_type(ref_key)
                    }
                    _ => true,
                };
                if !ref_ok {
                    continue;
                }
                if !Self::returns_nothing_next(&block.statements[index + 1], &blocks) {
                    continue;
                }
                let mut statements: Vec<SemanticStatement> = block.statements[..index].to_vec();
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(source),
                    },
                    evidence: block.statements[index].evidence.clone(),
                });
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
                break;
            }
        }

        if rewritten.is_empty() {
            None
        } else {
            Some(SemanticReachability::keep_reachable(method, &rewritten))
        }
    }

    fn returns_nothing_next(
        next: &SemanticStatement,
        blocks: &IndexMap<i32, &SemanticBlock>,
    ) -> bool {
        match &next.kind {
            SemanticStatementKind::Return { value: None } => true,
            SemanticStatementKind::Branch { target_block } => {
                blocks.get(target_block).is_some_and(|tail| {
                    tail.statements.len() == 1
                        && matches!(
                            tail.statements[0].kind,
                            SemanticStatementKind::Return { value: None }
                        )
                })
            }
            _ => false,
        }
    }

    fn apply_to_calls(method: SemanticMethod) -> SharedGenericReturnFoldingResult {
        let assignments = SemanticDefinitions::collect(&method);
        let writers = Self::collect_structure_writers(&method, &assignments);
        if writers.is_empty() {
            return SharedGenericReturnFoldingResult::new(method, 0);
        }

        let homes = Self::locate_calls(&method);
        let mut sites: Vec<ReturnSite> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(source) = Self::try_memcpy_to_shared_return(statement, &assignments)
                else {
                    continue;
                };
                let Some(call) = Self::try_returned_call(&source, &writers, &assignments) else {
                    continue;
                };
                let adjacent = Self::is_immediately_before(block, index, &call);
                sites.push(ReturnSite {
                    block_id: block.id,
                    index,
                    call,
                    adjacent,
                });
            }
        }

        if sites.is_empty() {
            return SharedGenericReturnFoldingResult::new(method, 0);
        }

        let mut next_local = Self::next_local_id(&method);
        let mut temps: HashMap<usize, Arc<SemanticExpression>> = HashMap::new();
        for site in &sites {
            if site.adjacent {
                continue;
            }
            let key = Arc::as_ptr(&site.call) as usize;
            if let Some(home) = homes.get(&key)
                && let Some(existing) = &home.assigned
            {
                temps.insert(key, existing.clone());
                continue;
            }
            let SemanticExpressionKind::Call { display_name, .. } = &site.call.kind else {
                continue;
            };
            let _ = display_name;
            let temp = {
                let SemanticExpressionKind::Call { display_name, .. } = &site.call.kind else {
                    unreachable!()
                };
                Arc::new(SemanticExpression::local(
                    next_local,
                    Some(display_name.clone()),
                    site.call.ty.clone(),
                    site.call.evidence.clone(),
                ))
            };
            next_local += 1;
            temps.insert(key, temp);
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(site) = sites
                    .iter()
                    .find(|site| site.block_id == block.id && site.index == index)
                {
                    changed = true;
                    let value = if site.adjacent {
                        Self::with_structure_return(&site.call, None)
                    } else {
                        temps
                            .get(&(Arc::as_ptr(&site.call) as usize))
                            .cloned()
                            .unwrap()
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(value) },
                        evidence: statement.evidence.clone(),
                    });
                    break;
                }

                if let Some(home_call) = Self::try_home_call(statement) {
                    let key = Arc::as_ptr(&home_call) as usize;
                    if let Some(home) = sites
                        .iter()
                        .find(|site| Arc::ptr_eq(&site.call, &home_call))
                    {
                        if home.adjacent {
                            changed = true;
                            continue;
                        }

                        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                            let stripped = Self::with_structure_return(&home_call, None);
                            if !Arc::ptr_eq(&stripped, value) {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: target.clone(),
                                        value: stripped,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                changed = true;
                                continue;
                            }
                            statements.push(statement.clone());
                            continue;
                        }

                        changed = true;
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: temps.get(&key).cloned().unwrap(),
                                value: Self::with_structure_return(&home_call, None),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        continue;
                    }
                }

                statements.push(statement.clone());
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let current = SemanticReachability::keep_reachable(&method, &rewritten);
        let current = Self::drop_empty_return_after_value(&current);
        SharedGenericReturnFoldingResult::new(current, sites.len() as i32)
    }

    fn with_structure_return(
        call: &Arc<SemanticExpression>,
        structure_return: Option<Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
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
            return call.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return,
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn collect_structure_writers(
        method: &SemanticMethod,
        assignments: &Definitions,
    ) -> HashMap<(i32, i64), Vec<Arc<SemanticExpression>>> {
        let mut writers: HashMap<(i32, i64), Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Call {
                        structure_return: Some(slot),
                        ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    let Some(key) = Self::try_slot(slot, assignments) else {
                        continue;
                    };
                    writers.entry(key).or_default().push(expression.clone());
                }
            }
        }
        writers
    }

    fn locate_calls(method: &SemanticMethod) -> HashMap<usize, CallHome> {
        let mut homes: HashMap<usize, CallHome> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(call) = Self::try_home_call(statement) else {
                    continue;
                };
                let assigned = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
                    _ => None,
                };
                homes.insert(
                    Arc::as_ptr(&call) as usize,
                    CallHome {
                        block_id: block.id,
                        index,
                        assigned,
                    },
                );
            }
        }
        homes
    }

    fn try_home_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => Self::as_call(value),
            SemanticStatementKind::Assign { value, .. } => Self::as_call(value),
            SemanticStatementKind::Return { value: Some(value) } => Self::as_call(value),
            _ => None,
        }
    }

    fn as_call(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
            Some(expression.clone())
        } else {
            None
        }
    }

    fn is_immediately_before(
        block: &SemanticBlock,
        memcpy_index: usize,
        call: &Arc<SemanticExpression>,
    ) -> bool {
        for index in (0..memcpy_index).rev() {
            if let Some(home) = Self::try_home_call(&block.statements[index]) {
                return Arc::ptr_eq(&home, call);
            }
            return false;
        }
        false
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        max + 1
    }

    fn try_returned_call(
        source: &Arc<SemanticExpression>,
        writers: &HashMap<(i32, i64), Vec<Arc<SemanticExpression>>>,
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let key = Self::try_slot(source, assignments)?;
        let calls = writers.get(&key)?;
        if calls.len() != 1 {
            return None;
        }
        Some(calls[0].clone())
    }

    fn try_memcpy_to_shared_return(
        statement: &SemanticStatement,
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            _ => return None,
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.memcpy" | "memcpy") || arguments.len() < 2 {
            return None;
        }
        if !Self::is_shared_return(&arguments[0], assignments) {
            return None;
        }
        Some(Arc::new(arguments[1].clone()))
    }

    fn is_shared_return(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let mut current = Arc::new(expression.clone());
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            return matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return");
        }
        false
    }

    fn try_slot(expression: &SemanticExpression, assignments: &Definitions) -> Option<(i32, i64)> {
        let current = Arc::new(expression.clone());
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                if let Some(definition) = assignments.get(id)
                    && let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &definition.kind
                    && matches!(operator.as_ref(), "+" | "-")
                    && let SemanticExpressionKind::Local { id: frame_id, .. } = &left.kind
                    && let Some(delta) = SemanticConstants::try_int64(right)
                {
                    return Some((
                        *frame_id,
                        if operator.as_ref() == "-" {
                            -delta
                        } else {
                            delta
                        },
                    ));
                }
                return Some((*id, 0));
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "-")
                && let SemanticExpressionKind::Local { id: base_id, .. } = &left.kind
                && let Some(amount) = SemanticConstants::try_int64(right)
            {
                return Some((
                    *base_id,
                    if operator.as_ref() == "-" {
                        -amount
                    } else {
                        amount
                    },
                ));
            }

            return None;
        }
        None
    }

    fn drop_empty_return_after_value(method: &SemanticMethod) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if block.statements.len() < 2 {
                continue;
            }
            let last = &block.statements[block.statements.len() - 1];
            let second_last = &block.statements[block.statements.len() - 2];
            if !matches!(last.kind, SemanticStatementKind::Return { value: None })
                || !matches!(
                    second_last.kind,
                    SemanticStatementKind::Return { value: Some(_) }
                )
            {
                continue;
            }
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(block.statements[..block.statements.len() - 1].to_vec()),
                    block.exception_successors.clone(),
                ),
            );
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    #[allow(dead_code)]
    fn _type_marker(_ty: &TypeKey) {}
}
