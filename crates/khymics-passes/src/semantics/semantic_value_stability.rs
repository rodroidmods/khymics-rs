//! Port of `Khymics.Decompiler/Semantics/SemanticValueStability.cs`.
//!
//! 把局部的定义式抄到一个使用点上，要求在那里重新求值还得到同一个值：定义式读的内存
//! （字段、数组元素、非常量地址的 load）在两点之间没被写过，读到的局部 / 形参没被改过。
//! 按 CFG 判：从每个定义点出发、不经过同一局部的另一次定义，能否带着「中间有写」走到使用点。
//! 走得到、或说不清（异常边、使用点前没有定义）就当作不稳定。
//!
//! NOTE(port): `CurrentInitOnlyFields` 的 AsyncLocal 换成 thread_local 双槽：C# 里单个
//! `IInitOnlyFieldLookup` 的适配器同时实现 `IInstanceFieldLookup`，Rust trait object 无法
//! 向下转型，故 init-only 与 instance-field 两槽分开登记（`use_init_only_fields`）。
//! `FactDbSemanticAdapters.IsByRefLike` 改问 instance 槽的 `is_by_ref_like`。
//! `KnownVectorConstants.Component`（foundation 未落地文件）在此以本地镜像承担。
//! core 的 `RuntimeIntrinsic` 没有 `Operation` 字段，已绑定运行时操作分支永不命中。

use std::cell::{OnceCell, Ref, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    InlinedAccessorKind, ManagedArrayType, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::caught_exception_load_folding::{CAUGHT_EXCEPTION_NAME, CAUGHT_WRAPPER_NAME};
use super::evaluation_effects::EvaluationEffects;
use super::inlined_accessors::InlinedAccessorPurity;
use super::known_pure_calls::KnownPureCalls;
use super::object_header_load::ObjectHeaderLoad;
use super::register_lanes::LOAD as REGISTER_LANES_LOAD;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInitOnlyFieldLookup, IInstanceFieldLookup};
use super::storage_regions::{StorageRegion, StorageRegions};
use super::unknown_store_folding::UnknownStoreFolding;
use super::wide_access_evidence::WideAccessEvidence;

thread_local! {
    static CURRENT_INIT_ONLY_FIELDS: RefCell<Option<Arc<dyn IInitOnlyFieldLookup>>> =
        const { RefCell::new(None) };
    static CURRENT_INSTANCE_FIELDS: RefCell<Option<Arc<dyn IInstanceFieldLookup>>> =
        const { RefCell::new(None) };
}

/// 离开作用域时恢复先前登记的字段事实（C# `RestoreInitOnlyFields`）。
pub struct InitOnlyFieldsRestore {
    previous_init_only: Option<Arc<dyn IInitOnlyFieldLookup>>,
    previous_instance: Option<Arc<dyn IInstanceFieldLookup>>,
}

impl Drop for InitOnlyFieldsRestore {
    fn drop(&mut self) {
        CURRENT_INIT_ONLY_FIELDS.with(|current| {
            *current.borrow_mut() = self.previous_init_only.take();
        });
        CURRENT_INSTANCE_FIELDS.with(|current| {
            *current.borrow_mut() = self.previous_instance.take();
        });
    }
}

/// 分析一个方法期间可用的 `readonly` 字段事实（管线在语义阶段入口设置，guard 释放时还原）。
pub fn use_init_only_fields(
    fields: Option<Arc<dyn IInitOnlyFieldLookup>>,
    instance_fields: Option<Arc<dyn IInstanceFieldLookup>>,
) -> InitOnlyFieldsRestore {
    let previous_init_only = CURRENT_INIT_ONLY_FIELDS.with(|current| {
        let mut slot = current.borrow_mut();
        let previous = slot.take();
        *slot = fields;
        previous
    });
    let previous_instance = CURRENT_INSTANCE_FIELDS.with(|current| {
        let mut slot = current.borrow_mut();
        let previous = slot.take();
        *slot = instance_fields;
        previous
    });
    InitOnlyFieldsRestore {
        previous_init_only,
        previous_instance,
    }
}

/// 当前 ambient 的 init-only 字段事实（C# `CurrentInitOnlyFields.Value`）。
pub fn current_init_only_fields() -> Option<Arc<dyn IInitOnlyFieldLookup>> {
    CURRENT_INIT_ONLY_FIELDS.with(|current| current.borrow().clone())
}

/// 当前 ambient 的实例字段事实（C# 里适配器同时实现 `IInstanceFieldLookup` 的那个槽）。
pub fn current_instance_fields() -> Option<Arc<dyn IInstanceFieldLookup>> {
    CURRENT_INSTANCE_FIELDS.with(|current| current.borrow().clone())
}

/// NOTE(port): `SemanticFlow::by_ref_locals` 的本地镜像（逻辑逐行对应
/// `SemanticFlow.cs`）：语句里被当作「按引用传出」的局部。`SemanticFlow` 模块
/// 在本轮接线时解析失败（E0432），故就地承担，lead 接线成功后可改引。
fn by_ref_locals(expression: &Arc<SemanticExpression>) -> Vec<i32> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    None = 0,
    Clean = 1,
    Dirty = 2,
}

impl Entry {
    fn union(self, other: Entry) -> Entry {
        match (self as u32) | (other as u32) {
            1 => Entry::Clean,
            2 => Entry::Dirty,
            3 => Entry::Dirty, // Clean|Dirty 并存时 C# 的 HasFlag(Dirty) 为真，下游按 Dirty 处理
            _ => Entry::None,
        }
    }

    fn has_clean(self) -> bool {
        (self as u32) & 1 != 0
    }

    fn has_dirty(self) -> bool {
        (self as u32) & 2 != 0
    }
}

type LocalSites = IndexMap<(i32, i32), Vec<i32>>;

/// 值稳定性分析器。构造时按块预扫描写表；缓存用 `RefCell` 承担（方法签名仍是 `&self`）。
pub struct SemanticValueStability {
    method: SemanticMethod,
    block_index: IndexMap<i32, usize>,
    memory_writes: IndexMap<i32, Vec<i32>>,
    local_writes: LocalSites,
    local_assignments: LocalSites,
    parameter_writes: LocalSites,
    parameter_assignments: LocalSites,
    entries: RefCell<IndexMap<(i32, bool, bool), (Arc<SemanticExpression>, IndexMap<i32, Entry>)>>,
    reads: RefCell<IndexMap<i32, (Arc<SemanticExpression>, ValueReads)>>,
    written_locals: HashSet<i32>,
    address_taken_locals: HashSet<i32>,
    definitions: RefCell<Option<IndexMap<i32, Arc<SemanticExpression>>>>,
    fresh_non_escaping_arrays: RefCell<Option<HashSet<i32>>>,
    precise_writes: RefCell<IndexMap<usize, Option<AccessRoot>>>,
    indirect_targets: RefCell<Option<Vec<i32>>>,
    register_writes: RefCell<Option<IndexMap<(i32, i32), RegisterWriteSet>>>,
    /// 定义表达式按 Arc 指针缓存 `has_effects`（同一表达式在每句的稳定快照里会被反复查询）。
    effect_cache: RefCell<IndexMap<usize, bool>>,
    immutable: Option<ImmutableStorage>,
    /// `StorageRegions` 只在构造时按定义表建一次（原先每次查询都克隆整张定义表并新建，
    /// 内部的 `forms` / `written` 缓存全被丢掉）。
    regions: OnceCell<StorageRegions>,
    /// 有「非整颗赋值」写点的局部（`has_in_place_mutation` 原先逐查询线性扫全部写点表）。
    in_place_mutated: HashSet<i32>,
}

impl SemanticValueStability {
    pub fn new(method: &SemanticMethod) -> Self {
        let mut block_index: IndexMap<i32, usize> = IndexMap::new();
        let mut memory_writes: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut local_writes: LocalSites = IndexMap::new();
        let mut local_assignments: LocalSites = IndexMap::new();
        let mut parameter_writes: LocalSites = IndexMap::new();
        let mut parameter_assignments: LocalSites = IndexMap::new();
        let mut address_taken_locals: HashSet<i32> = HashSet::new();

        fn add(map: &mut LocalSites, key: (i32, i32), index: i32) {
            map.entry(key).or_default().push(index);
        }

        for (block_position, block) in method.blocks.iter().enumerate() {
            block_index.insert(block.id, block_position);
            let mut writes: Vec<i32> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let index = index as i32;
                if Self::writes_memory(statement) {
                    writes.push(index);
                }

                match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            add(&mut local_writes, (block.id, *id), index);
                            add(&mut local_assignments, (block.id, *id), index);
                        }
                        SemanticExpressionKind::Parameter {
                            index: parameter_index,
                            ..
                        } => {
                            add(&mut parameter_writes, (block.id, *parameter_index), index);
                            add(
                                &mut parameter_assignments,
                                (block.id, *parameter_index),
                                index,
                            );
                        }
                        SemanticExpressionKind::Field { .. } => {
                            if let Some(root) = Self::value_root(target) {
                                Self::add_root_write(
                                    &mut local_writes,
                                    &mut parameter_writes,
                                    block.id,
                                    &root,
                                    index,
                                );
                            }
                        }
                        _ => {}
                    },
                    SemanticStatementKind::StoreIntrinsic { .. } => {
                        for root in Self::store_value_roots(statement) {
                            Self::add_root_write(
                                &mut local_writes,
                                &mut parameter_writes,
                                block.id,
                                &root,
                                index,
                            );
                        }
                    }
                    _ => {}
                }

                // 按引用交出去的局部由被调方改写。
                for root in SemanticExpressionWalk::roots(statement)
                    .iter()
                    .flat_map(by_ref_locals)
                {
                    add(&mut local_writes, (block.id, root), index);
                }

                // 值类型局部 / 形参（或它的值类型字段）作接收者的实例调用拿走的是它的地址。
                for call in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Call {
                        inlined_accessor,
                        receiver: Some(receiver),
                        ..
                    } = &call.kind
                    else {
                        continue;
                    };
                    if *inlined_accessor != InlinedAccessorKind::Getter
                        && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    {
                        let root = if matches!(receiver.kind, SemanticExpressionKind::Field { .. })
                        {
                            Self::value_root(receiver)
                        } else {
                            Some(receiver.clone())
                        };
                        if let Some(root) = root {
                            Self::add_root_write(
                                &mut local_writes,
                                &mut parameter_writes,
                                block.id,
                                &root,
                                index,
                            );
                        }
                    }
                }
                // 追踪地址逃逸的局部。
                Self::collect_address_taken_in_statement(statement, &mut address_taken_locals);
                // lambda / 局部函数体可捕获并修改外部局部。
                Self::collect_lambda_captured_writes(statement, &mut address_taken_locals);
            }

            memory_writes.insert(block.id, writes);
        }

        let written_locals: HashSet<i32> = local_writes.keys().map(|(_, local)| *local).collect();
        let mut in_place_mutated: HashSet<i32> = HashSet::new();
        for ((block, local), sites) in local_writes.iter() {
            let assigned = local_assignments.get(&(*block, *local));
            let assign_count = assigned.map(|value| value.len()).unwrap_or(0);
            if sites.len() > assign_count
                || sites
                    .iter()
                    .any(|site| !assigned.is_some_and(|assigned| assigned.contains(site)))
            {
                in_place_mutated.insert(*local);
            }
        }
        let immutable = ImmutableStorage::for_method(method);

        Self {
            method: method.clone(),
            block_index,
            memory_writes,
            local_writes,
            local_assignments,
            parameter_writes,
            parameter_assignments,
            entries: RefCell::new(IndexMap::new()),
            reads: RefCell::new(IndexMap::new()),
            written_locals,
            address_taken_locals,
            definitions: RefCell::new(None),
            fresh_non_escaping_arrays: RefCell::new(None),
            precise_writes: RefCell::new(IndexMap::new()),
            indirect_targets: RefCell::new(None),
            register_writes: RefCell::new(None),
            effect_cache: RefCell::new(IndexMap::new()),
            immutable,
            regions: OnceCell::new(),
            in_place_mutated,
        }
    }

    fn has_effects_cached(&self, expression: &Arc<SemanticExpression>) -> bool {
        let key = Arc::as_ptr(expression) as usize;
        if let Some(cached) = self.effect_cache.borrow().get(&key) {
            return *cached;
        }
        let value = Self::has_effects(expression);
        self.effect_cache.borrow_mut().insert(key, value);
        value
    }

    fn block(&self, id: i32) -> Option<&SemanticBlock> {
        self.block_index
            .get(&id)
            .and_then(|position| self.method.blocks.get(*position))
    }

    fn add_root_write(
        local_writes: &mut LocalSites,
        parameter_writes: &mut LocalSites,
        block: i32,
        root: &Arc<SemanticExpression>,
        index: i32,
    ) {
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => {
                local_writes.entry((block, *id)).or_default().push(index);
            }
            SemanticExpressionKind::Parameter {
                index: parameter_index,
                ..
            } => {
                parameter_writes
                    .entry((block, *parameter_index))
                    .or_default()
                    .push(index);
            }
            _ => {}
        }
    }

    pub fn collect_address_taken_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::collect_address_taken_in_statement(statement, &mut result);
            Self::collect_lambda_captured_writes(statement, &mut result);
        }
        result.into_iter().collect()
    }

    fn collect_lambda_captured_writes(
        statement: &SemanticStatement,
        address_taken: &mut HashSet<i32>,
    ) {
        for root in SemanticExpressionWalk::roots(statement) {
            for lambda in SemanticExpressionWalk::all(Some(&root)) {
                if !matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                    continue;
                }
                for inner in lambda.body_statements() {
                    Self::collect_address_taken_in_statement(inner, address_taken);
                    match &inner.kind {
                        SemanticStatementKind::Assign { target, .. } => match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                address_taken.insert(*id);
                            }
                            SemanticExpressionKind::Field { .. } => {
                                if let Some(root) = Self::value_root(target)
                                    && let SemanticExpressionKind::Local { id, .. } = &root.kind
                                {
                                    address_taken.insert(*id);
                                }
                            }
                            _ => {}
                        },
                        SemanticStatementKind::StoreIntrinsic { .. } => {
                            for store_root in Self::store_value_roots(inner) {
                                if let SemanticExpressionKind::Local { id, .. } = &store_root.kind {
                                    address_taken.insert(*id);
                                }
                            }
                        }
                        _ => {}
                    }

                    for inner_root in SemanticExpressionWalk::roots(inner) {
                        for by_ref_local in by_ref_locals(&inner_root) {
                            address_taken.insert(by_ref_local);
                        }

                        for call in SemanticExpressionWalk::all(Some(&inner_root)) {
                            let SemanticExpressionKind::Call {
                                inlined_accessor,
                                receiver: Some(receiver),
                                ..
                            } = &call.kind
                            else {
                                continue;
                            };
                            if *inlined_accessor != InlinedAccessorKind::Getter
                                && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                            {
                                let root_node = if matches!(
                                    receiver.kind,
                                    SemanticExpressionKind::Field { .. }
                                ) {
                                    Self::value_root(receiver)
                                } else {
                                    Some(receiver.clone())
                                };
                                if let Some(root) = root_node
                                    && let SemanticExpressionKind::Local { id, .. } = &root.kind
                                {
                                    address_taken.insert(*id);
                                }
                            }
                        }
                    }

                    Self::collect_lambda_captured_writes(inner, address_taken);
                }
            }
        }
    }

    fn collect_address_taken_in_statement(
        statement: &SemanticStatement,
        address_taken: &mut HashSet<i32>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                    && matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Self::mark_address_taken_target(value, address_taken);
                Self::collect_address_taken_in_expression(value, address_taken, false);
                return;
            }
            SemanticStatementKind::Assign { target, value } => {
                // 左值里的 `Unsafe.As<T, F>(ref local)` 仅就地写入 local，不逃逸其地址。
                Self::collect_address_taken_in_expression(
                    target,
                    address_taken,
                    Self::is_in_place_unsafe_ref_call(target),
                );
                // 右值写入非指针/非 byref 类型的目标时，顶层 `Unsafe.As<T, F>(ref local)` 仅按值就地读取。
                Self::collect_address_taken_in_expression(
                    value,
                    address_taken,
                    !Self::is_pointer_carrier(&target.ty)
                        && Self::is_in_place_unsafe_ref_call(value),
                );
                return;
            }
            SemanticStatementKind::StoreIntrinsic { .. } => {
                Self::collect_address_taken_in_store_intrinsic(statement, address_taken);
                return;
            }
            _ => {}
        }

        for root in SemanticExpressionWalk::roots(statement) {
            Self::collect_address_taken_in_expression(&root, address_taken, false);
        }
    }

    fn collect_address_taken_in_store_intrinsic(
        store: &SemanticStatement,
        address_taken: &mut HashSet<i32>,
    ) {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return;
        };
        if arguments.len() < 2 {
            for argument in arguments.iter() {
                Self::collect_address_taken_in_expression(argument, address_taken, false);
            }
            return;
        }

        let address_start = match store.known_address_start() {
            Some(start) => start as usize,
            None => {
                if arguments.len() >= 3
                    && SemanticConstants::try_int64(arguments.last().expect("non-empty")).is_some()
                {
                    arguments.len() - 2
                } else {
                    arguments.len() - 1
                }
            }
        };
        for (i, argument) in arguments.iter().enumerate() {
            // 被存入内存的值若是 &x，则地址逃逸；目的地址（含 ptr.add(&x, off)）仅就地写入，不逃逸。
            Self::collect_address_taken_in_expression(argument, address_taken, i >= address_start);
        }
    }

    fn collect_address_taken_in_expression(
        expression: &SemanticExpression,
        address_taken: &mut HashSet<i32>,
        direct_non_retaining_call_arg: bool,
    ) {
        match &expression.kind {
            SemanticExpressionKind::AddressOf { target } => {
                if !direct_non_retaining_call_arg {
                    Self::mark_address_taken_target(target, address_taken);
                }
                Self::collect_address_taken_in_expression(
                    target,
                    address_taken,
                    direct_non_retaining_call_arg,
                );
            }
            SemanticExpressionKind::Dereference { pointer } => {
                // 解引用 `*(ptr)` 仅在当前位置读写，不把指针保存到外部。
                Self::collect_address_taken_in_expression(pointer, address_taken, true);
            }
            SemanticExpressionKind::Call { .. }
                if Self::is_in_place_unsafe_ref_call(expression) =>
            {
                let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                if let Some(receiver) = receiver {
                    Self::collect_address_taken_in_expression(receiver, address_taken, false);
                }
                for (i, argument) in arguments.iter().enumerate() {
                    Self::collect_address_taken_in_expression(
                        argument,
                        address_taken,
                        i == 0 && direct_non_retaining_call_arg,
                    );
                }
            }
            SemanticExpressionKind::Call { .. } => {
                let call_may_retain = Self::call_may_retain_pointer(expression);
                let SemanticExpressionKind::Call {
                    receiver,
                    structure_return,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                if let Some(receiver) = receiver {
                    Self::collect_address_taken_in_expression(
                        receiver,
                        address_taken,
                        !call_may_retain,
                    );
                }
                if let Some(structure_return) = structure_return {
                    Self::collect_address_taken_in_expression(
                        structure_return,
                        address_taken,
                        !call_may_retain,
                    );
                }
                for argument in arguments.iter() {
                    Self::collect_address_taken_in_expression(
                        argument,
                        address_taken,
                        !call_may_retain,
                    );
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                if matches!(name.as_ref(), "ptr.add" | "ptr.sub") && !arguments.is_empty() {
                    Self::collect_address_taken_in_expression(
                        &arguments[0],
                        address_taken,
                        direct_non_retaining_call_arg,
                    );
                    for argument in arguments.iter().skip(1) {
                        Self::collect_address_taken_in_expression(argument, address_taken, false);
                    }
                    return;
                }

                if name.starts_with("load.") || name.starts_with("truncateload.") {
                    for argument in arguments.iter() {
                        Self::collect_address_taken_in_expression(argument, address_taken, true);
                    }
                    return;
                }

                if name.starts_with("call.") {
                    let intrinsic_may_retain = Self::is_pointer_carrier(&expression.ty);
                    if let Some(structure_return) = structure_return {
                        Self::collect_address_taken_in_expression(
                            structure_return,
                            address_taken,
                            !intrinsic_may_retain,
                        );
                    }
                    for argument in arguments.iter() {
                        Self::collect_address_taken_in_expression(
                            argument,
                            address_taken,
                            !intrinsic_may_retain,
                        );
                    }
                    for float_register in float_registers.iter() {
                        Self::collect_address_taken_in_expression(
                            float_register,
                            address_taken,
                            false,
                        );
                    }
                    return;
                }

                for child in SemanticExpressionWalk::children(expression) {
                    Self::collect_address_taken_in_expression(&child, address_taken, false);
                }
            }
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    Self::collect_address_taken_in_expression(&child, address_taken, false);
                }
            }
        }
    }

    fn is_in_place_unsafe_ref_call(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call { method: Some(method), .. }
            if method.declaring_type.namespace.as_ref() == "System.Runtime.CompilerServices"
                && method.declaring_type.name.as_ref() == "Unsafe"
                && matches!(method.name.as_ref(), "As" | "Add" | "AddByteOffset" | "AsRef"))
    }

    fn mark_address_taken_target(
        target: &Arc<SemanticExpression>,
        address_taken: &mut HashSet<i32>,
    ) {
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => {
                address_taken.insert(*id);
            }
            SemanticExpressionKind::Field { .. } => {
                if let Some(root) = Self::value_root(target)
                    && let SemanticExpressionKind::Local { id, .. } = &root.kind
                {
                    address_taken.insert(*id);
                }
            }
            _ => {}
        }
    }

    fn call_may_retain_pointer(call: &SemanticExpression) -> bool {
        if Self::is_pointer_carrier(&call.ty) {
            return true;
        }

        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };

        if let Some(method) = method
            && Self::is_known_by_ref_like_type(&method.declaring_type)
        {
            return true;
        }

        if !parameter_types.is_empty() {
            for param in parameter_types.iter() {
                // 接收非托管指针（T* / void*）的方法即使返回 void，也可能将指针持久化到字段/静态变量中。
                if matches!(param, TypeConstraint::NativePointer { .. }) {
                    return true;
                }

                if let TypeConstraint::ManagedByRef { ty: Some(pt), .. } = param
                    && (Self::is_known_by_ref_like_type(pt)
                        || (pt.namespace.as_ref() == "System"
                            && matches!(pt.name.as_ref(), "IntPtr" | "UIntPtr")))
                {
                    return true;
                }
            }
        }

        false
    }

    fn is_pointer_carrier(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => {
                Self::is_known_by_ref_like_type(ty)
                    || (ty.namespace.as_ref() == "System"
                        && matches!(ty.name.as_ref(), "IntPtr" | "UIntPtr"))
            }
            _ => false,
        }
    }

    fn is_known_by_ref_like_type(key: &TypeKey) -> bool {
        (current_instance_fields().is_some_and(|lookup| lookup.is_by_ref_like(key) == Some(true)))
            || (key.namespace.as_ref() == "System"
                && (matches!(
                    key.name.as_ref(),
                    "Span`1"
                        | "ReadOnlySpan`1"
                        | "TypedReference"
                        | "ArgIterator"
                        | "RuntimeArgumentHandle"
                ) || key.name.starts_with("Span<")
                    || key.name.starts_with("ReadOnlySpan<")))
    }

    /// `local` 的定义式 `definition` 在 `block` 第 `index` 句处重新求值是否等于该局部此时的值。
    pub fn is_stable_at(
        &self,
        local: i32,
        definition: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> bool {
        self.is_stable_at_inner(local, definition, block, index, false, true)
    }

    /// `local` 最近一次被赋值成 `definition` 之后，到 `block` 第 `index` 句为止，
    /// 定义式读的东西没再被写过。局部自己被就地改写不算一次新的定义。
    pub fn is_unchanged_since_assigned(
        &self,
        local: i32,
        definition: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> bool {
        self.is_stable_at_inner(local, definition, block, index, false, true)
    }

    /// 同 `is_unchanged_since_assigned`，只看定义式读的局部 / 形参，不看内存。
    pub fn is_address_unchanged_since_assigned(
        &self,
        local: i32,
        definition: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) -> bool {
        self.is_stable_at_inner(local, definition, block, index, true, true)
    }

    /// 一颗值重新求值时依赖的可变状态：读的内存落在哪些片区，读了哪些局部 / 形参。
    pub fn dependencies_of(
        &self,
        value: &SemanticExpression,
        regions: &StorageRegions,
        tracked: Option<&dyn Fn(&SemanticExpression) -> bool>,
    ) -> ValueDependencies {
        let definitions = self.definitions_ref();
        let reads = ValueReads::of(
            value,
            &definitions,
            self.immutable.as_ref(),
            Some(&self.address_taken_locals),
        );
        let mut memory = StorageRegion::NONE;
        if reads.memory {
            SemanticExpressionWalk::for_each_ref(value, &mut |node| {
                if ValueReads::is_memory_read(
                    node,
                    &definitions,
                    self.immutable.as_ref(),
                    Some(&self.address_taken_locals),
                ) && tracked.is_none_or(|tracked| !tracked(node))
                {
                    memory |= if matches!(node.ty, TypeConstraint::ManagedByRef { .. }) {
                        StorageRegion::ANY
                    } else if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && self.address_taken_locals.contains(id)
                    {
                        StorageRegion::FRAME
                    } else {
                        regions.of_read(node)
                    };
                }
            });
        }

        ValueDependencies {
            memory,
            locals: reads.locals.clone(),
            parameters: reads.parameters.clone(),
            addressed_locals: reads.addressed_locals.clone(),
            addressed_parameters: reads.addressed_parameters.clone(),
        }
    }

    /// 块 `block` 第 `index` 句执行完改掉的状态：写到的内存片区、改掉的局部 / 形参。
    pub fn writes_at(&self, block: i32, index: i32, regions: &StorageRegions) -> StatementWrites {
        let memory = match (self.memory_writes.get(&block), self.block(block)) {
            (Some(writes), Some(found))
                if writes.binary_search(&index).is_ok()
                    && (index as usize) < found.statements.len() =>
            {
                let statement = &found.statements[index as usize];
                regions.written(statement)
            }
            _ => StorageRegion::NONE,
        };

        let register_writes = self.register_writes_ref();
        let Some(registers) = register_writes.get(&(block, index)) else {
            return if memory == StorageRegion::NONE {
                StatementWrites::nothing()
            } else {
                StatementWrites {
                    memory,
                    ..StatementWrites::nothing()
                }
            };
        };

        StatementWrites {
            memory,
            locals: registers.locals.clone(),
            assigned_locals: registers.assigned_locals.clone(),
            parameters: registers.parameters.clone(),
            assigned_parameters: registers.assigned_parameters.clone(),
        }
    }

    fn register_writes_ref(&self) -> Ref<'_, IndexMap<(i32, i32), RegisterWriteSet>> {
        if self.register_writes.borrow().is_none() {
            let mut by_statement: IndexMap<(i32, i32), RegisterWriteSet> = IndexMap::new();
            fn note(
                by_statement: &mut IndexMap<(i32, i32), RegisterWriteSet>,
                sites: &LocalSites,
                list: fn(&mut RegisterWriteSet) -> &mut Vec<i32>,
            ) {
                for ((block, id), indexes) in sites.iter() {
                    for index in indexes {
                        let set = by_statement
                            .entry((*block, *index))
                            .or_insert_with(RegisterWriteSet::default);
                        let ids = list(set);
                        if !ids.contains(id) {
                            ids.push(*id);
                        }
                    }
                }
            }

            note(&mut by_statement, &self.local_writes, |set| &mut set.locals);
            note(&mut by_statement, &self.local_assignments, |set| {
                &mut set.assigned_locals
            });
            note(&mut by_statement, &self.parameter_writes, |set| {
                &mut set.parameters
            });
            note(&mut by_statement, &self.parameter_assignments, |set| {
                &mut set.assigned_parameters
            });
            *self.register_writes.borrow_mut() = Some(by_statement);
        }
        Ref::map(self.register_writes.borrow(), |slot| {
            slot.as_ref().expect("register_writes initialized above")
        })
    }

    fn definitions_ref(&self) -> Ref<'_, IndexMap<i32, Arc<SemanticExpression>>> {
        if self.definitions.borrow().is_none() {
            let collected = SemanticDefinitions::collect(&self.method);
            *self.definitions.borrow_mut() = Some(collected);
        }
        Ref::map(self.definitions.borrow(), |slot| {
            slot.as_ref().expect("definitions initialized above")
        })
    }

    fn regions_ref(&self) -> &StorageRegions {
        // C# 的 `_regions ??= new StorageRegions(...)` 单例缓存语义。
        self.regions.get_or_init(|| {
            let definitions = self.definitions_ref();
            StorageRegions::new((*definitions).clone(), None, StorageRegion::ANY)
        })
    }

    fn is_stable_at_inner(
        &self,
        local: i32,
        definition: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
        registers_only: bool,
        assignments_only: bool,
    ) -> bool {
        let definitions = self.definitions_ref();
        let cached_hit = {
            let cache = self.reads.borrow();
            cache
                .get(&local)
                .is_some_and(|(cached_definition, _)| Arc::ptr_eq(cached_definition, definition))
        };
        if !cached_hit {
            let mut reads0 = ValueReads::of(
                definition,
                &definitions,
                self.immutable.as_ref(),
                Some(&self.address_taken_locals),
            );
            let mut read_region = StorageRegion::NONE;
            let mut precise_reads: Option<Arc<[AccessRoot]>> = None;
            if reads0.memory {
                let regions = self.regions_ref();
                let mut precise_builder: Vec<AccessRoot> = Vec::new();
                let mut all_precise = true;
                SemanticExpressionWalk::for_each_ref(definition, &mut |node| {
                    if ValueReads::is_memory_read(
                        node,
                        &definitions,
                        self.immutable.as_ref(),
                        Some(&self.address_taken_locals),
                    ) {
                        read_region |= if matches!(node.ty, TypeConstraint::ManagedByRef { .. }) {
                            StorageRegion::ANY
                        } else if let SemanticExpressionKind::Local { id, .. } = &node.kind
                            && self.address_taken_locals.contains(id)
                        {
                            StorageRegion::FRAME
                        } else {
                            regions.of_read(node)
                        };
                        if all_precise {
                            match Self::try_precise_read_root(node, &definitions) {
                                Some(root) => precise_builder.push(root),
                                None => all_precise = false,
                            }
                        }
                    }
                });

                if read_region == StorageRegion::NONE {
                    read_region = StorageRegion::ANY;
                }

                if all_precise && !precise_builder.is_empty() {
                    precise_reads = Some(Arc::from(precise_builder));
                }
            }

            // 若目标局部自身存在原地修改或被取址，同样破坏稳定性。
            let target_mutated = self.has_in_place_mutation(local);
            let target_address_taken = self.address_taken_locals.contains(&local);
            if target_mutated && !reads0.locals.contains(&local) {
                reads0.locals.insert(local);
            }

            if target_address_taken {
                reads0.memory = true;
                read_region |= StorageRegion::FRAME;
                precise_reads = None;
            }

            reads0.region = read_region;
            reads0.precise_reads = precise_reads;
            self.reads
                .borrow_mut()
                .insert(local, (definition.clone(), reads0));
        }
        let reads_guard = self.reads.borrow();
        let cached_reads = &reads_guard
            .get(&local)
            .expect("reads cache populated above")
            .1;
        let reads_owned = if registers_only {
            let mut copy = cached_reads.clone();
            copy.memory = false;
            Some(copy)
        } else {
            None
        };
        let reads: &ValueReads = reads_owned.as_ref().unwrap_or(cached_reads);
        if reads.is_invariant() {
            return true;
        }

        let Some(use_block) = self.block(block) else {
            return false;
        };

        let sites = self.definition_sites(local, block, assignments_only);
        let nearest = sites
            .iter()
            .copied()
            .filter(|site| *site < index)
            .max()
            .unwrap_or(-1);
        if nearest >= 0 {
            return !self.clobbers(block, nearest + 1, index, reads);
        }

        let entry = {
            let entries = self.entries(local, definition, reads, registers_only, assignments_only);
            entries.get(&use_block.id).copied().unwrap_or(Entry::None)
        };
        entry == Entry::Clean && !self.clobbers(block, 0, index, reads)
    }

    fn has_in_place_mutation(&self, local: i32) -> bool {
        self.in_place_mutated.contains(&local)
    }

    /// `block` 第 `index` 句处还能原样抄过来的定义。
    pub fn definitions_at<'a>(
        &'a self,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        block: i32,
        index: i32,
    ) -> StableDefinitions<'a> {
        StableDefinitions::new(self, definitions, block, index, false, false)
    }

    /// 同 `definitions_at`，只看定义式读的局部 / 形参在两点之间有没有被改写，不看内存。
    pub fn register_stable_definitions_at<'a>(
        &'a self,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        block: i32,
        index: i32,
    ) -> StableDefinitions<'a> {
        StableDefinitions::new(self, definitions, block, index, false, true)
    }

    /// 同 `definitions_at`，再去掉定义式里带调用 / 分配 / await 的。
    pub fn copyable_definitions_at<'a>(
        &'a self,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        block: i32,
        index: i32,
    ) -> StableDefinitions<'a> {
        StableDefinitions::new(self, definitions, block, index, true, false)
    }

    /// 定义式里带调用 / 分配 / await 的（抄一份会多执行一次）。
    pub fn has_effects(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| match &item.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor, ..
                } => {
                    *inlined_accessor == InlinedAccessorKind::None
                        && !KnownPureCalls::is_pure(item)
                        && !KnownPureCalls::is_pure_value_query(item)
                }
                SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::StackAlloc { .. } => true,
                SemanticExpressionKind::NewObject { .. } => {
                    if matches!(item.ty, TypeConstraint::ManagedValue { .. }) {
                        !KnownPureCalls::is_pure_new_object(item)
                    } else {
                        true
                    }
                }
                SemanticExpressionKind::Unary { operator, .. } => matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ),
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    EvaluationEffects::writes_memory(item)
                        || name.starts_with("call.")
                        || name.starts_with("atomic.")
                        || Self::is_acquire_or_exclusive_arm64_intrinsic(name)
                }
                _ => false,
            })
    }

    /// `StoreIntrinsic` 地址部分指向的值类型局部 / 形参。
    fn store_value_roots(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return Vec::new();
        };
        if arguments.len() < 2 {
            return Vec::new();
        }

        let start = match statement.known_address_start() {
            Some(known) => known as usize,
            None => {
                if arguments.len() >= 3
                    && SemanticConstants::try_int64(arguments.last().expect("non-empty")).is_some()
                {
                    arguments.len() - 2
                } else {
                    arguments.len() - 1
                }
            }
        };
        let mut result: Vec<Arc<SemanticExpression>> = Vec::new();
        for argument in arguments.iter().skip(start) {
            let mut address = Arc::new(argument.clone());
            if let Some((peeled, _)) = UnknownStoreFolding::try_address(&address) {
                address = peeled;
            }

            match &address.kind {
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                    if matches!(address.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    result.push(address);
                }
                SemanticExpressionKind::Field { .. } => {
                    if let Some(root) = Self::value_root(&address) {
                        result.push(root);
                    }
                }
                _ => {}
            }
        }
        result
    }

    /// 字段读写的接收者链一路都是值类型、根是局部或形参时给出那个根。
    /// 借用版 `value_root(...).is_some()`：不克隆接收者链。
    fn is_value_root(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &field.kind
        else {
            return false;
        };
        let mut current: &SemanticExpression = receiver;
        for _ in 0..16 {
            if !matches!(
                current.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Float { .. }
            ) {
                return false;
            }
            match &current.kind {
                SemanticExpressionKind::Local { .. } => return true,
                SemanticExpressionKind::Parameter { index, .. } => {
                    return *index >= 0 && !ByRefParameterAccessFolding::is_by_ref(current);
                }
                SemanticExpressionKind::Field {
                    receiver: Some(inner),
                    is_static: false,
                    ..
                } => {
                    current = inner;
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(_),
                    receiver: Some(inlined),
                    ..
                } => {
                    current = inlined;
                }
                _ => return false,
            }
        }
        false
    }

    fn value_root(field: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &field.kind
        else {
            return None;
        };
        let mut current: Arc<SemanticExpression> = receiver.clone();
        for _ in 0..16 {
            if !matches!(
                current.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Float { .. }
            ) {
                return None;
            }

            match &current.kind {
                SemanticExpressionKind::Local { .. } => return Some(current),
                SemanticExpressionKind::Parameter { index, .. } => {
                    // `this` 以及 `ref`/`out`/`in` 形参指向调用方存储，不是私有栈值副本。
                    return if *index >= 0 && !ByRefParameterAccessFolding::is_by_ref(&current) {
                        Some(current)
                    } else {
                        None
                    };
                }
                SemanticExpressionKind::Field {
                    receiver: Some(inner),
                    is_static: false,
                    ..
                } => {
                    current = inner.clone();
                }
                // 折回的 getter 在二进制里就是一次字段读，链照样往里走。
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(_),
                    receiver: Some(inlined),
                    ..
                } => {
                    current = inlined.clone();
                }
                _ => return None,
            }
        }

        None
    }

    /// 局部在赋值之外有没有被就地改写过。
    pub fn is_written_in_place(&self, local: i32) -> bool {
        self.local_writes.iter().any(|((block, key_local), sites)| {
            *key_local == local
                && sites.len()
                    != self
                        .local_assignments
                        .get(&(*block, local))
                        .map(|assigned| assigned.len())
                        .unwrap_or(0)
        })
    }

    fn definition_sites(&self, local: i32, block: i32, assignments_only: bool) -> &[i32] {
        let map = if assignments_only {
            &self.local_assignments
        } else {
            &self.local_writes
        };
        map.get(&(block, local))
            .map(|sites| sites.as_slice())
            .unwrap_or(&[])
    }

    /// 每块入口处的状态：从某个定义点干净地 / 带着写走到这里。
    fn entries(
        &self,
        local: i32,
        definition: &Arc<SemanticExpression>,
        reads: &ValueReads,
        registers_only: bool,
        assignments_only: bool,
    ) -> std::cell::Ref<'_, IndexMap<i32, Entry>> {
        {
            let cache = self.entries.borrow();
            if let Some((cached_definition, _)) =
                cache.get(&(local, registers_only, assignments_only))
                && Arc::ptr_eq(cached_definition, definition)
            {
                return std::cell::Ref::map(cache, |map| {
                    &map.get(&(local, registers_only, assignments_only))
                        .expect("checked above")
                        .1
                });
            }
        }

        let indirect = {
            // Clone out of the borrow first: holding `cached` across the match
            // makes the `borrow_mut` in the None arm panic (already borrowed).
            let cached = { self.indirect_targets.borrow().clone() };
            match cached {
                Some(targets) => targets,
                None => {
                    let targets = SemanticReachability::indirect_targets(&self.method);
                    *self.indirect_targets.borrow_mut() = Some(targets.clone());
                    targets
                }
            }
        };

        let mut entries: IndexMap<i32, Entry> = IndexMap::new();
        let mut pending: std::collections::VecDeque<i32> = std::collections::VecDeque::new();

        fn reach(
            entries: &mut IndexMap<i32, Entry>,
            pending: &mut std::collections::VecDeque<i32>,
            block: i32,
            state: Entry,
        ) {
            let before = entries.get(&block).copied().unwrap_or(Entry::None);
            if (before as u32) | (state as u32) != before as u32 {
                entries.insert(block, before.union(state));
                pending.push_back(block);
            }
        }

        // 用闭包无法借用 self 的多个字段，Leave 展开为内联代码块函数式地调用 reach。
        fn leave<F>(reach_fn: &mut F, block: &SemanticBlock, exit: Entry, indirect: &[i32])
        where
            F: FnMut(i32, Entry),
        {
            for successor in SemanticReachability::statement_successors(block) {
                reach_fn(successor, exit);
            }

            // 跳转表的目标不在语句里：没有语句前驱、又不是落地点的块都算间接分支的后继。
            if !indirect.is_empty()
                && block.statements.iter().any(|statement| {
                    matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                })
            {
                for successor in indirect {
                    reach_fn(*successor, exit);
                }
            }

            if !block.exception_successors.is_empty() {
                // 抛出点在块中间，抛之前写了多少说不清。
                for successor in block.exception_successors.iter() {
                    reach_fn(*successor, Entry::Dirty);
                }
            }
        }

        // 这一段里没有赋值的局部：定义在段外，入口处还是那颗值。
        let has_definitions = if assignments_only {
            self.local_assignments
                .keys()
                .any(|(_, key_local)| *key_local == local)
        } else {
            self.written_locals.contains(&local)
        };
        if !has_definitions {
            reach(
                &mut entries,
                &mut pending,
                self.method.entry_block_id,
                Entry::Clean,
            );
        }

        for block in self.method.blocks.iter() {
            let sites = self.definition_sites(local, block.id, assignments_only);
            if !sites.is_empty() {
                let last = *sites.iter().max().expect("non-empty");
                let exit =
                    if self.clobbers(block.id, last + 1, block.statements.len() as i32, reads) {
                        Entry::Dirty
                    } else {
                        Entry::Clean
                    };
                let mut reach_fn = |target: i32, state: Entry| {
                    reach(&mut entries, &mut pending, target, state);
                };
                leave(&mut reach_fn, block, exit, &indirect);
            }
        }

        while let Some(current) = pending.pop_front() {
            let Some(block) = self.block(current) else {
                continue;
            };
            if !self
                .definition_sites(local, current, assignments_only)
                .is_empty()
            {
                // 再定义的块从自己的定义点重新开始，入口状态不往下传。
                continue;
            }

            let state = entries[&current];
            let mut exit = if state.has_dirty() {
                Entry::Dirty
            } else {
                Entry::None
            };
            if state.has_clean() {
                exit = exit.union(
                    if self.clobbers(current, 0, block.statements.len() as i32, reads) {
                        Entry::Dirty
                    } else {
                        Entry::Clean
                    },
                );
            }

            let mut reach_fn = |target: i32, next_state: Entry| {
                reach(&mut entries, &mut pending, target, next_state);
            };
            leave(&mut reach_fn, block, exit, &indirect);
        }

        self.entries.borrow_mut().insert(
            (local, registers_only, assignments_only),
            (definition.clone(), entries),
        );
        std::cell::Ref::map(self.entries.borrow(), |map| {
            &map.get(&(local, registers_only, assignments_only))
                .expect("inserted above")
                .1
        })
    }

    /// `[from, to)` 里有没有写到定义式读的东西。
    fn clobbers(&self, block: i32, from: i32, to: i32, reads: &ValueReads) -> bool {
        if from >= to {
            return false;
        }

        if reads.memory
            && let Some(writes) = self.memory_writes.get(&block)
        {
            let read_region = if reads.region == StorageRegion::NONE {
                StorageRegion::ANY
            } else {
                reads.region
            };
            if read_region == StorageRegion::ANY && reads.precise_reads.is_none() {
                if writes.iter().any(|index| *index >= from && *index < to) {
                    return true;
                }
            } else {
                let regions = self.regions_ref();
                let Some(block_data) = self.block(block) else {
                    return true;
                };
                for index in writes {
                    if *index < from || *index >= to {
                        continue;
                    }

                    let statement = &block_data.statements[*index as usize];
                    if read_region != StorageRegion::ANY
                        && !StorageRegions::may_overlap(read_region, regions.written(statement))
                    {
                        continue;
                    }

                    if let Some(precise_reads) = &reads.precise_reads
                        && let Some(precise_write) = self.precise_write_root(statement)
                        && !self.any_precise_overlap(precise_reads, &precise_write)
                    {
                        continue;
                    }

                    return true;
                }
            }
        }

        for local in reads.locals.iter() {
            if self
                .local_writes
                .get(&(block, *local))
                .is_some_and(|sites| sites.iter().any(|index| *index >= from && *index < to))
            {
                return true;
            }
        }

        for parameter in reads.parameters.iter() {
            if self
                .parameter_writes
                .get(&(block, *parameter))
                .is_some_and(|sites| sites.iter().any(|index| *index >= from && *index < to))
            {
                return true;
            }
        }

        // 只当地址基址用的值类型局部 / 形参：整颗另赋才算。
        for local in reads.addressed_locals.iter() {
            if self
                .local_assignments
                .get(&(block, *local))
                .is_some_and(|sites| sites.iter().any(|index| *index >= from && *index < to))
            {
                return true;
            }
        }

        for parameter in reads.addressed_parameters.iter() {
            if self
                .parameter_assignments
                .get(&(block, *parameter))
                .is_some_and(|sites| sites.iter().any(|index| *index >= from && *index < to))
            {
                return true;
            }
        }

        false
    }

    /// 可能写内存的语句：非局部目标的赋值、存储内建、调用 / 分配 / 运行期调用。
    pub fn writes_memory(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. }
            | SemanticStatementKind::MemoryFence { .. } => return true,
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Parameter { .. })
                    && ByRefParameterAccessFolding::is_by_ref(target) =>
            {
                return true;
            }
            SemanticStatementKind::Assign { target, .. }
                if matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                    && matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                return true;
            }
            SemanticStatementKind::Assign { target, .. }
                if !matches!(
                    target.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) =>
            {
                return true;
            }
            _ => {}
        }

        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| Self::evaluation_writes_memory(node))
    }

    /// 求值这一个节点本身（子表达式另算）可能写内存：调用 / 分配 / 运行期调用。
    pub fn evaluation_writes_memory(expression: &SemanticExpression) -> bool {
        EvaluationEffects::writes_memory(expression)
    }

    /// 不写内存的运行期内建：读、指针算术、条件码、值拼装、元数据句柄、只在寄存器里算的 arm64 指令。
    pub fn is_pure_intrinsic(name: &str) -> bool {
        name.starts_with("load.")
            || name.starts_with("truncateload.")
            || name.starts_with("ptr.")
            || name.starts_with("condition.")
            || name.starts_with("insert.")
            || name.starts_with("metadata.")
            || name.starts_with("typeof:")
            || name.starts_with("runtime.icall:")
            || name.starts_with("local.function:")
            || name.starts_with("abi.")
            || name.starts_with("ssa.")
            || matches!(
                name,
                "runtime.methodinfo"
                    | "runtime.shared_return"
                    | "runtime.structure_return"
                    | "il2cpp.virtual"
                    | "il2cpp.interface"
                    | "frame.reloaded_pointer"
                    | "ReadGlobal"
                    | "Default"
                    | "cselect"
                    | "const.lookup"
                    | "sizeof"
                    | "Uninitialized"
                    | "stack.argument"
                    | "analyst.read"
                    | "cast"
                    | "to.pointer"
                    | "from.pointer"
                    | "ToPointer"
                    | "FromPointer"
            )
            || name == CAUGHT_EXCEPTION_NAME
            || name == CAUGHT_WRAPPER_NAME
            || Self::is_register_only_arm64_intrinsic(name)
    }

    /// 保留助记符、只读写寄存器与标志的 arm64 内建。
    pub fn is_register_only_arm64_intrinsic(name: &str) -> bool {
        name.strip_prefix("arm64.")
            .is_some_and(Self::is_register_only_arm64)
    }

    pub fn is_acquire_or_exclusive_arm64_intrinsic(name: &str) -> bool {
        let Some(mnemonic) = name.strip_prefix("arm64.") else {
            return false;
        };
        mnemonic.starts_with("ldar")
            || mnemonic.starts_with("ldax")
            || mnemonic.starts_with("ldxr")
            || mnemonic.starts_with("ldapr")
            || matches!(mnemonic, "ldxp" | "ldaxp")
    }

    pub fn is_arm64_memory_load_intrinsic(name: &str) -> bool {
        let Some(mnemonic) = name.strip_prefix("arm64.") else {
            return false;
        };
        !mnemonic.ends_with("_writeback") && mnemonic.starts_with("ld")
    }

    /// 保留助记符的 arm64 内建只读写寄存器与标志；会写内存的存储、原子、屏障等除外。
    fn is_register_only_arm64(mnemonic: &str) -> bool {
        const ATOMIC_LOAD_OPERATIONS: [&str; 8] = [
            "ldadd", "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin",
        ];
        mnemonic.ends_with("_writeback")
            || !(mnemonic.starts_with("st")
                || mnemonic.starts_with("cas")
                || mnemonic.starts_with("swp")
                || mnemonic.starts_with("ldar")
                || mnemonic.starts_with("ldax")
                || mnemonic.starts_with("ldxr")
                || mnemonic.starts_with("ldapr")
                || matches!(mnemonic, "ldxp" | "ldaxp")
                || ATOMIC_LOAD_OPERATIONS
                    .iter()
                    .any(|prefix| mnemonic.starts_with(prefix))
                || matches!(
                    mnemonic,
                    "dc" | "ic"
                        | "at"
                        | "tlbi"
                        | "sys"
                        | "sysl"
                        | "msr"
                        | "svc"
                        | "hvc"
                        | "smc"
                        | "brk"
                        | "hlt"
                        | "dmb"
                        | "dsb"
                        | "isb"
                        | "clrex"
                ))
    }

    fn try_precise_read_root(
        node: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<AccessRoot> {
        match &node.kind {
            SemanticExpressionKind::Field { .. } => {
                Self::try_precise_field_root(node, true, definitions)
            }
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(accessed),
                receiver: Some(receiver),
                ..
            } => {
                let synthetic = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: accessed.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                };
                Self::try_precise_field_root(&synthetic, true, definitions)
            }
            SemanticExpressionKind::ArrayElement { array, .. } => Some(AccessRoot {
                kind: AccessRootKind::ArrayElement,
                field: FieldKey::new(TypeKey::default(), ""),
                array_local: Self::unwrap_local(array, definitions),
                is_wide: false,
                offset: -1,
                width: 0,
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 2
                && !ManagedArrayType::is_array(&arguments[0].ty)
                && SemanticConstants::try_int64(&arguments[1])
                    .is_some_and(|offset| offset >= 0)
                && *access_width > 0 =>
            {
                // NOTE(port): `owner` 是 C# 模式里的 ManagedReference.Type（owner 类型键）。
                let owner = match &arguments[0].ty {
                    TypeConstraint::ManagedReference { ty: Some(key), .. } => key.clone(),
                    _ => return None,
                };
                Some(AccessRoot {
                    kind: AccessRootKind::ClassOffsetRange,
                    field: FieldKey::new(owner, ""),
                    array_local: None,
                    is_wide: false,
                    offset: SemanticConstants::try_int64(&arguments[1]).expect("checked above"),
                    width: *access_width,
                })
            }
            _ => None,
        }
    }

    fn precise_write_root(&self, statement: &SemanticStatement) -> Option<AccessRoot> {
        let key = statement as *const SemanticStatement as usize;
        if let Some(known) = self.precise_writes.borrow().get(&key) {
            return known.clone();
        }

        let definitions = self.definitions_ref();
        let mut root: Option<AccessRoot> = None;
        if !SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| EvaluationEffects::writes_memory(node))
            && let SemanticStatementKind::Assign { target, .. } = &statement.kind
        {
            root = match &target.kind {
                SemanticExpressionKind::Field { .. } => {
                    Self::try_precise_field_root(target, false, &definitions)
                }
                SemanticExpressionKind::ArrayElement { array, .. } => Some(AccessRoot {
                    kind: AccessRootKind::ArrayElement,
                    field: FieldKey::new(TypeKey::default(), ""),
                    array_local: Self::unwrap_local(array, &definitions),
                    is_wide: false,
                    offset: -1,
                    width: 0,
                }),
                _ => None,
            };
        }

        self.precise_writes.borrow_mut().insert(key, root.clone());
        root
    }

    fn try_precise_field_root(
        field: &SemanticExpression,
        allow_wide_on_array: bool,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<AccessRoot> {
        let is_wide = WideAccessEvidence::read(&field.evidence).is_some();
        Self::try_precise_field_parts(field, is_wide, allow_wide_on_array, definitions, 0)
    }

    fn try_precise_field_parts(
        field: &SemanticExpression,
        is_wide: bool,
        allow_wide_on_array: bool,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<AccessRoot> {
        if depth >= 16 {
            return None;
        }
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return None;
        };
        if *is_static {
            return Some(AccessRoot {
                kind: AccessRootKind::StaticField,
                field: key.clone(),
                array_local: None,
                is_wide,
                offset: -1,
                width: 0,
            });
        }

        let receiver = receiver.as_ref()?;

        if matches!(receiver.ty, TypeConstraint::ManagedReference { .. }) {
            return Some(AccessRoot {
                kind: AccessRootKind::ClassField,
                field: key.clone(),
                array_local: None,
                is_wide,
                offset: -1,
                width: 0,
            });
        }

        if let SemanticExpressionKind::ArrayElement { array, .. } = &receiver.kind {
            if is_wide && !allow_wide_on_array {
                return None;
            }
            return Some(AccessRoot {
                kind: AccessRootKind::ArrayElement,
                field: FieldKey::new(TypeKey::default(), ""),
                array_local: Self::unwrap_local(array, definitions),
                is_wide: false,
                offset: -1,
                width: 0,
            });
        }

        if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
            match &receiver.kind {
                SemanticExpressionKind::Field { .. } => {
                    return Self::try_precise_field_parts(
                        receiver,
                        is_wide,
                        allow_wide_on_array,
                        definitions,
                        depth + 1,
                    );
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(accessed),
                    receiver: Some(inlined),
                    ..
                } => {
                    let synthetic = SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: accessed.clone(),
                            receiver: Some(inlined.clone()),
                            is_static: false,
                        },
                        ty: receiver.ty.clone(),
                        evidence: receiver.evidence.clone(),
                    };
                    return Self::try_precise_field_parts(
                        &synthetic,
                        is_wide,
                        allow_wide_on_array,
                        definitions,
                        depth + 1,
                    );
                }
                _ => {}
            }
        }

        None
    }

    fn unwrap_local(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i32> {
        let mut current: &SemanticExpression = expression;
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return None;
            };
            match definitions.get(id) {
                Some(next) if matches!(next.kind, SemanticExpressionKind::Local { .. }) => {
                    current = next.as_ref();
                }
                _ => return Some(*id),
            }
        }

        None
    }

    fn any_precise_overlap(&self, reads: &[AccessRoot], write: &AccessRoot) -> bool {
        reads
            .iter()
            .any(|read| self.may_precise_overlap(read, write))
    }

    fn may_precise_overlap(&self, read: &AccessRoot, write: &AccessRoot) -> bool {
        if read.kind == AccessRootKind::ClassOffsetRange {
            if matches!(
                write.kind,
                AccessRootKind::StaticField | AccessRootKind::ArrayElement
            ) {
                return false;
            }

            if write.kind == AccessRootKind::ClassField {
                if write.is_wide {
                    return true;
                }

                if let Some(lookup) = current_instance_fields()
                    && let Some(write_offset) = lookup.instance_field_offset(&write.field)
                    && Self::field_byte_width(
                        &write.field,
                        write_offset,
                        lookup.as_ref(),
                        &self.method.method.declaring_type,
                    ) > 0
                {
                    let write_width = Self::field_byte_width(
                        &write.field,
                        write_offset,
                        lookup.as_ref(),
                        &self.method.method.declaring_type,
                    ) as i64;
                    return read.offset < write_offset + write_width
                        && write_offset < read.offset + read.width as i64;
                }
            }

            return true;
        }

        if read.kind != write.kind {
            // ECMA-335 托管对象模型：静态存储、引用类型实例字段与数组元素三者互不相交。
            return false;
        }

        match read.kind {
            AccessRootKind::StaticField | AccessRootKind::ClassField => {
                read.is_wide
                    || write.is_wide
                    || (read.field.name == write.field.name
                        && TypeKey::same_definition(
                            &read.field.declaring_type,
                            &write.field.declaring_type,
                        ))
                    || (read.kind == AccessRootKind::ClassField
                        && TypeKey::same_definition(
                            &read.field.declaring_type,
                            &write.field.declaring_type,
                        )
                        && Self::fields_overlap_explicitly_ambient(
                            &read.field,
                            &write.field,
                            &self.method.method.declaring_type,
                        ))
            }
            AccessRootKind::ArrayElement => {
                (read.array_local.is_some() && read.array_local == write.array_local)
                    || !(write.array_local.is_some_and(|written_local| {
                        self.is_fresh_non_escaping_array(written_local)
                    }) || read
                        .array_local
                        .is_some_and(|read_local| self.is_fresh_non_escaping_array(read_local)))
            }
            AccessRootKind::ClassOffsetRange => true,
        }
    }

    /// 显式布局联合体：同一类型上两个不同名字的字段若字节偏移区间重叠，则必然互为别名。
    pub fn fields_overlap_explicitly_ambient(
        left: &FieldKey,
        right: &FieldKey,
        context: &TypeKey,
    ) -> bool {
        match current_instance_fields() {
            Some(lookup) => Self::fields_overlap_explicitly(left, right, lookup.as_ref(), context),
            None => false,
        }
    }

    pub fn fields_overlap_explicitly(
        left: &FieldKey,
        right: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let (Some((left_off, left_width)), Some((right_off, right_width))) = (
            Self::try_field_offset_and_width(left, lookup, context),
            Self::try_field_offset_and_width(right, lookup, context),
        ) else {
            return false;
        };

        if left_width <= 0 || right_width <= 0 {
            return left_off == right_off;
        }

        left_off < right_off + right_width as i64 && right_off < left_off + left_width as i64
    }

    fn try_field_offset_and_width(
        field: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(i64, i32)> {
        if let Some(ref_offset) = lookup.instance_field_offset(field) {
            let width = Self::field_byte_width(field, ref_offset, lookup, context);
            return Some((ref_offset, width));
        }

        if let Some(value_fields) =
            lookup.complete_unboxed_instance_fields(&field.declaring_type, Some(context))
        {
            for (field_off, binding) in &value_fields {
                if binding.key.name == field.name {
                    return Some((
                        *field_off,
                        Self::type_byte_width(&binding.ty, lookup, context),
                    ));
                }
            }
        }

        None
    }

    fn field_byte_width(
        field: &FieldKey,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        // 先按字段名查，避免显式布局联合体按偏移查询返回歧义。
        let resolved = lookup
            .find_instance_field_by_name(&field.declaring_type, &field.name, Some(context))
            .or_else(|| lookup.find_instance_field(&field.declaring_type, offset, Some(context)));
        match resolved {
            Some(binding) => Self::type_byte_width(&binding.ty, lookup, context),
            None => 0,
        }
    }

    fn type_byte_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            TypeConstraint::ManagedValue { ty, .. } => {
                lookup.unboxed_instance_size(ty, Some(context)).unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// 本方法内单次 `new T[…]` 分配且从未逃逸的数组局部。
    fn is_fresh_non_escaping_array(&self, local_id: i32) -> bool {
        if self.fresh_non_escaping_arrays.borrow().is_none() {
            let collected = self.collect_fresh_non_escaping_arrays();
            *self.fresh_non_escaping_arrays.borrow_mut() = Some(collected);
        }
        self.fresh_non_escaping_arrays
            .borrow()
            .as_ref()
            .is_some_and(|set| set.contains(&local_id))
    }

    fn collect_fresh_non_escaping_arrays(&self) -> HashSet<i32> {
        let definitions = self.definitions_ref();
        let mut candidates: HashSet<i32> = HashSet::new();
        for (id, definition) in definitions.iter() {
            if matches!(definition.kind, SemanticExpressionKind::NewArray { .. }) {
                candidates.insert(*id);
            }
        }

        if candidates.is_empty() {
            return candidates;
        }

        for statement in self
            .method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::NewArray { .. }) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    if candidates.contains(id) {
                        for child in SemanticExpressionWalk::children(value) {
                            Self::check_escapes(&child, &mut candidates);
                        }
                    }
                }
                SemanticStatementKind::Return {
                    value: Some(returned),
                    ..
                } if matches!(returned.kind, SemanticExpressionKind::Local { .. }) => {}
                _ => {
                    for root in SemanticExpressionWalk::roots(statement) {
                        Self::check_escapes(&root, &mut candidates);
                    }
                }
            }

            if candidates.is_empty() {
                break;
            }
        }

        candidates
    }

    fn check_escapes(expression: &Arc<SemanticExpression>, candidates: &mut HashSet<i32>) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                candidates.remove(id);
            }
            // 取数组元素地址或被闭包捕获的数组会立即逃逸，不得豁免。
            SemanticExpressionKind::AddressOf { .. } | SemanticExpressionKind::Lambda { .. } => {
                for node in SemanticExpressionWalk::all(Some(expression)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        candidates.remove(id);
                    }
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::check_escapes(receiver, candidates);
                }
                for (i, argument) in arguments.iter().enumerate() {
                    let is_by_ref_arg = !parameter_types.is_empty()
                        && i < parameter_types.len()
                        && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. });
                    if is_by_ref_arg {
                        let argument_arc = Arc::new(argument.clone());
                        for node in SemanticExpressionWalk::all(Some(&argument_arc)) {
                            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                                candidates.remove(id);
                            }
                        }
                    } else {
                        Self::check_escapes(&Arc::new(argument.clone()), candidates);
                    }
                }
            }
            SemanticExpressionKind::ArrayElement { array, .. } => {
                if matches!(expression.ty, TypeConstraint::ManagedByRef { .. }) {
                    for node in SemanticExpressionWalk::all(Some(expression)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            candidates.remove(id);
                        }
                    }
                    return;
                }

                for child in SemanticExpressionWalk::children(expression) {
                    if Arc::ptr_eq(&child, array)
                        && matches!(child.kind, SemanticExpressionKind::Local { .. })
                    {
                        continue;
                    }
                    Self::check_escapes(&child, candidates);
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if matches!(receiver.kind, SemanticExpressionKind::Local { .. })
                && matches!(key.name.as_ref(), "Length" | "LongLength") => {}
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "array.length"
                && arguments.len() == 1
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) => {}
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=")
                && ((matches!(left.kind, SemanticExpressionKind::Local { .. })
                    && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                    || (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                        && matches!(right.kind, SemanticExpressionKind::Local { .. }))) => {}
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    Self::check_escapes(&child, candidates);
                }
            }
        }
    }
}

#[derive(Clone, Default)]
struct RegisterWriteSet {
    locals: Vec<i32>,
    assigned_locals: Vec<i32>,
    parameters: Vec<i32>,
    assigned_parameters: Vec<i32>,
}

/// `block` 第 `index` 句处还能原样抄过来的定义视图（C# `StableDefinitions`）。
pub struct StableDefinitions<'a> {
    stability: &'a SemanticValueStability,
    definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    block: i32,
    index: i32,
    exclude_effects: bool,
    registers_only: bool,
    stable: RefCell<IndexMap<i32, bool>>,
}

impl<'a> StableDefinitions<'a> {
    fn new(
        stability: &'a SemanticValueStability,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        block: i32,
        index: i32,
        exclude_effects: bool,
        registers_only: bool,
    ) -> Self {
        Self {
            stability,
            definitions,
            block,
            index,
            exclude_effects,
            registers_only,
            stable: RefCell::new(IndexMap::new()),
        }
    }

    /// 按原表回答「这个局部有没有记下的定义」：抄不过来不等于没定义。
    pub fn contains_key(&self, key: i32) -> bool {
        self.definitions.contains_key(&key)
    }

    /// 稳定才给定义式（C# `TryGetValue` 的语义）。
    pub fn try_get(&self, key: i32) -> Option<Arc<SemanticExpression>> {
        let value = self.definitions.get(&key)?.clone();
        let stable = {
            let mut cache = self.stable.borrow_mut();
            match cache.get(&key) {
                Some(stable) => *stable,
                None => {
                    let stable = !(self.exclude_effects
                        && self.stability.has_effects_cached(&value))
                        && self.stability.is_stable_at_inner(
                            key,
                            &value,
                            self.block,
                            self.index,
                            self.registers_only,
                            true,
                        );
                    cache.insert(key, stable);
                    stable
                }
            }
        };
        if stable { Some(value) } else { None }
    }

    pub fn get(&self, key: i32) -> Option<Arc<SemanticExpression>> {
        self.try_get(key)
    }

    pub fn keys(&self) -> Vec<i32> {
        self.definitions
            .keys()
            .copied()
            .filter(|key| self.try_get(*key).is_some())
            .collect()
    }

    pub fn len(&self) -> usize {
        self.keys().len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys().is_empty()
    }

    pub fn iter(&self) -> Vec<(i32, Arc<SemanticExpression>)> {
        self.definitions
            .iter()
            .filter_map(|(key, _)| self.try_get(*key).map(|value| (*key, value)))
            .collect()
    }

    pub fn to_map(&self) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut map = IndexMap::with_capacity(self.definitions.len());
        for key in self.definitions.keys() {
            if let Some(value) = self.try_get(*key) {
                map.insert(*key, value);
            }
        }
        map
    }
}

/// `readonly` 字段的读在两点之间不会被写到（见 C# 类注释）。
struct ImmutableStorage {
    init_only: Arc<dyn IInitOnlyFieldLookup>,
    instance: Option<Arc<dyn IInstanceFieldLookup>>,
    declaring_type: TypeKey,
    written_fields: Vec<FieldKey>,
    written_ranges: Vec<(TypeKey, i64, i32)>,
}

impl ImmutableStorage {
    fn new(
        init_only: Arc<dyn IInitOnlyFieldLookup>,
        instance: Option<Arc<dyn IInstanceFieldLookup>>,
        method: &SemanticMethod,
    ) -> Self {
        let mut written_fields: Vec<FieldKey> = Vec::new();
        let mut written_ranges: Vec<(TypeKey, i64, i32)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => {
                    if let SemanticExpressionKind::Field { key, .. } = &target.kind
                        && !written_fields.iter().any(|existing| {
                            existing.name == key.name
                                && TypeKey::same_definition(
                                    &existing.declaring_type,
                                    &key.declaring_type,
                                )
                        })
                    {
                        written_fields.push(key.clone());
                    }
                }
                SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } => {
                    if arguments.len() >= 2 {
                        let address = &arguments[arguments.len() - 2];
                        let offset = &arguments[arguments.len() - 1];
                        if let TypeConstraint::ManagedReference {
                            ty: Some(owner), ..
                        } = &address.ty
                            && let Some(at) = SemanticConstants::try_int64(offset)
                        {
                            written_ranges.push((
                                owner.clone(),
                                at,
                                if *access_width > 0 { *access_width } else { 16 },
                            ));
                        }
                    }
                }
                _ => {}
            }

            // 方法内对 readonly 字段取地址时，绝不能视作不可变。
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::AddressOf { target } = &node.kind
                    && let SemanticExpressionKind::Field { key, .. } = &target.kind
                    && !written_fields.iter().any(|existing| {
                        existing.name == key.name
                            && TypeKey::same_definition(
                                &existing.declaring_type,
                                &key.declaring_type,
                            )
                    })
                {
                    written_fields.push(key.clone());
                }
            }
        }

        Self {
            init_only,
            instance,
            declaring_type: method.method.declaring_type.clone(),
            written_fields,
            written_ranges,
        }
    }

    fn for_method(method: &SemanticMethod) -> Option<Self> {
        let fields = current_init_only_fields()?;
        if matches!(method.method.name.as_ref(), ".ctor" | ".cctor") {
            return None;
        }
        Some(Self::new(fields, current_instance_fields(), method))
    }

    fn field(&self, field: &SemanticExpression) -> bool {
        self.field_inner(field, 0)
    }

    fn field_inner(&self, field: &SemanticExpression, depth: i32) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return false;
        };

        depth < 8
            && !self.written_fields.iter().any(|existing| {
                existing.name == key.name
                    && TypeKey::same_definition(&existing.declaring_type, &key.declaring_type)
            })
            && (Self::is_known_immutable_static_constant(field)
                || (self.init_only.is_init_only(key) == Some(true) && *is_static)
                || (matches!(receiver, Some(inner) if matches!(inner.kind, SemanticExpressionKind::Field { .. }) && matches!(inner.ty, TypeConstraint::ManagedValue { .. }))
                    && receiver
                        .as_ref()
                        .is_some_and(|inner| self.field_inner(inner, depth + 1)))
                || (self.init_only.is_init_only(key) == Some(true)
                    && match receiver.as_deref() {
                        // 值类型实例方法里的 this 可被整颗覆盖，readonly 字段也会变。
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Parameter { index: -1, .. },
                            ..
                        }) => !matches!(
                            self.instance.as_ref().and_then(|lookup| {
                                lookup
                                    .is_value_type(&key.declaring_type, Some(&self.declaring_type))
                            }),
                            Some(true)
                        ),
                        Some(receiver_expr)
                            if matches!(
                                receiver_expr.ty,
                                TypeConstraint::ManagedReference { .. }
                            ) =>
                        {
                            match self.instance.as_ref() {
                                None => true,
                                Some(lookup) => {
                                    lookup.is_value_type(
                                        &key.declaring_type,
                                        Some(&self.declaring_type),
                                    ) != Some(true)
                                }
                            }
                        }
                        Some(inner)
                            if matches!(inner.kind, SemanticExpressionKind::Field { .. })
                                && matches!(inner.ty, TypeConstraint::ManagedValue { .. }) =>
                        {
                            self.field_inner(inner, depth + 1)
                        }
                        _ => false,
                    }))
    }

    fn is_known_immutable_static_constant(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
            return false;
        };
        *is_static
            && (known_vector_component(&key.declaring_type.name, &key.name).is_some()
                || (key.declaring_type.namespace.as_ref() == "UnityEngine"
                    && matches!(
                        key.declaring_type.name.as_ref(),
                        "Quaternion" | "Color" | "Matrix4x4" | "Vector2Int" | "Vector3Int"
                    )
                    && matches!(
                        key.name.as_ref(),
                        "identity"
                            | "zero"
                            | "one"
                            | "white"
                            | "black"
                            | "red"
                            | "green"
                            | "blue"
                            | "clear"
                            | "gray"
                            | "grey"
                            | "yellow"
                            | "cyan"
                            | "magenta"
                            | "up"
                            | "down"
                            | "left"
                            | "right"
                            | "forward"
                            | "back"
                    )))
    }

    /// 对象上按位移的读：`load.unknown(obj, off)` / `load.compound(obj, off)`，宽度取访存指令的。
    fn load(&self, load: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || arguments.len() != 2
            || *access_width <= 0
        {
            return false;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &arguments[0].ty
        else {
            return false;
        };
        let Some(at) = SemanticConstants::try_int64(&arguments[1]) else {
            return false;
        };
        let width = *access_width as i64;
        !self
            .written_ranges
            .iter()
            .any(|(written_owner, written_offset, written_width)| {
                written_owner == owner
                    && *written_offset < at + width
                    && at < *written_offset + *written_width as i64
            })
            && self.init_only.is_init_only_range(owner, at, *access_width) == Some(true)
    }
}

/// NOTE(port): `KnownVectorConstants.Component(type, constant, "x")` 本地镜像
/// （`KnownVectorConstants.cs` 是 foundation 文件但尚未落地；逻辑与原式一致）。
fn known_vector_component(type_name: &str, constant: &str) -> Option<f64> {
    if !matches!(type_name, "Vector2" | "Vector3" | "Vector4") {
        return None;
    }
    let name = constant.strip_suffix("Vector").unwrap_or(constant);
    // 只问 "x" 分量：("one", _) 与 ("right", "x") 为 1，其余具名常量 x 分量为 0。
    match name {
        "zero" => Some(0.0),
        "one" | "right" => Some(1.0),
        "up" | "forward" | "down" | "left" | "back" => Some(0.0),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessRootKind {
    ClassField,
    ClassOffsetRange,
    StaticField,
    ArrayElement,
}

/// ECMA-335 托管对象模型下的精确内存读/写根。
#[derive(Clone, Debug)]
struct AccessRoot {
    kind: AccessRootKind,
    field: FieldKey,
    array_local: Option<i32>,
    is_wide: bool,
    offset: i64,
    width: i32,
}

/// 定义式读到的可变状态。
#[derive(Clone, Debug)]
struct ValueReads {
    memory: bool,
    locals: IndexSet<i32>,
    parameters: IndexSet<i32>,
    addressed_locals: IndexSet<i32>,
    addressed_parameters: IndexSet<i32>,
    region: StorageRegion,
    precise_reads: Option<Arc<[AccessRoot]>>,
}

impl ValueReads {
    fn is_invariant(&self) -> bool {
        !self.memory
            && self.locals.is_empty()
            && self.parameters.is_empty()
            && self.addressed_locals.is_empty()
            && self.addressed_parameters.is_empty()
    }

    fn of(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        immutable: Option<&ImmutableStorage>,
        address_taken_locals: Option<&HashSet<i32>>,
    ) -> Self {
        if let Some((storage, _)) = UnknownStoreFolding::try_address_ref(expression)
            && matches!(storage.ty, TypeConstraint::ManagedValue { .. })
        {
            match &storage.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    return Self {
                        memory: false,
                        locals: IndexSet::new(),
                        parameters: IndexSet::new(),
                        addressed_locals: IndexSet::from([*id]),
                        addressed_parameters: IndexSet::new(),
                        region: StorageRegion::ANY,
                        precise_reads: None,
                    };
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    return Self {
                        memory: false,
                        locals: IndexSet::new(),
                        parameters: IndexSet::new(),
                        addressed_locals: IndexSet::new(),
                        addressed_parameters: IndexSet::from([*index]),
                        region: StorageRegion::ANY,
                        precise_reads: None,
                    };
                }
                _ => {}
            }
        }

        let mut memory = false;
        let mut locals: IndexSet<i32> = IndexSet::new();
        let mut parameters: IndexSet<i32> = IndexSet::new();
        SemanticExpressionWalk::for_each_ref(expression, &mut |item| match &item.kind {
            SemanticExpressionKind::Local { id, .. } => {
                locals.insert(*id);
                if matches!(item.ty, TypeConstraint::ManagedByRef { .. })
                    || address_taken_locals.is_some_and(|taken| taken.contains(id))
                {
                    memory = true;
                }
            }
            SemanticExpressionKind::Parameter { .. } => {
                if let SemanticExpressionKind::Parameter { index, .. } = &item.kind {
                    parameters.insert(*index);
                }
                if ByRefParameterAccessFolding::is_by_ref(item) {
                    memory = true;
                }
            }
            _ => {
                memory |= Self::is_memory_read(item, definitions, immutable, address_taken_locals);
            }
        });

        Self {
            memory,
            locals,
            parameters,
            addressed_locals: IndexSet::new(),
            addressed_parameters: IndexSet::new(),
            region: StorageRegion::ANY,
            precise_reads: None,
        }
    }

    /// 这一个结点本身（子表达式另算）读不读可变内存。
    fn is_memory_read(
        item: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        immutable: Option<&ImmutableStorage>,
        address_taken_locals: Option<&HashSet<i32>>,
    ) -> bool {
        match &item.kind {
            // 值类型局部 / 形参的字段：读的是那颗值自己（根局部另由 Local 分支记下）。
            SemanticExpressionKind::Field {
                is_static: false, ..
            } if SemanticValueStability::is_value_root(item) => false,
            // 折回的 getter 与字段读同账。
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(accessed),
                receiver: Some(receiver),
                ..
            } => {
                let synthetic = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: accessed.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: item.ty.clone(),
                    evidence: item.evidence.clone(),
                };
                if SemanticValueStability::is_value_root(&synthetic) {
                    return false;
                }
                // 纯数学调用与值类型纯查询只看接收者与实参（C# 顺序：getter-值根之后、readonly 之前）。
                if KnownPureCalls::is_pure(item) || KnownPureCalls::is_pure_value_query(item) {
                    return false;
                }
                if immutable.is_some_and(|immutable| immutable.field(&synthetic)) {
                    return false;
                }
                // 其余按下面的 Call 分支处理（读内存）。
                true
            }
            // 纯数学调用与值类型纯查询只看接收者与实参。
            SemanticExpressionKind::Call { .. }
                if KnownPureCalls::is_pure(item) || KnownPureCalls::is_pure_value_query(item) =>
            {
                false
            }
            // readonly 字段：接收者另由各分支记下。
            SemanticExpressionKind::Field { .. }
                if immutable.is_some_and(|immutable| immutable.field(item)) =>
            {
                false
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. }
                if immutable.is_some_and(|immutable| immutable.load(item)) =>
            {
                false
            }
            // 值类型局部 / 按值形参上按常数位移的读：同字段读一样读的是那颗值自己。
            SemanticExpressionKind::RuntimeIntrinsic { .. }
                if super::semantic_forwarding::SemanticForwarding::is_value_offset_load(item) =>
            {
                false
            }
            // 调用、分配、栈分配、指针解引用在别处重算不是同一个值。
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::StackAlloc { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::NewObject { .. } => {
                !matches!(item.ty, TypeConstraint::ManagedValue { .. })
                    || !KnownPureCalls::is_pure_new_object(item)
            }
            SemanticExpressionKind::Parameter { .. }
                if ByRefParameterAccessFolding::is_by_ref(item) =>
            {
                true
            }
            SemanticExpressionKind::Local { id, .. } => {
                matches!(item.ty, TypeConstraint::ManagedByRef { .. })
                    || address_taken_locals.is_some_and(|taken| taken.contains(id))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                // 取寄存器 / 聚合值的一条 lane 不经内存；其余 load.* 读内存（除非常量地址/类读）。
                if (name.starts_with("load.") || name.starts_with("truncateload."))
                    && name.as_ref() != "load.compound_part"
                    && name.as_ref() != REGISTER_LANES_LOAD
                    && !arguments.iter().all(Self::is_constant_address)
                    && !Self::is_class_read(item, definitions, 0)
                {
                    return true;
                }
                // 调用、原子、获取/独占 ARM64 加载、普通 ARM64 访存加载或其他非纯运行期内建均可能读内存。
                name.starts_with("call.")
                    || name.starts_with("atomic.")
                    || SemanticValueStability::is_arm64_memory_load_intrinsic(name)
                    || !SemanticValueStability::is_pure_intrinsic(name)
            }
            _ => false,
        }
    }

    /// 读对象头或顺着它读 `Il2CppClass`：对象活着时它的类不会变。
    fn is_class_read(
        load: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if ObjectHeaderLoad::is(load) {
            return true;
        }

        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        depth < 4
            && !arguments.is_empty()
            && Self::is_class_pointer(&arguments[0], definitions, depth + 1)
    }

    fn is_class_pointer(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                Self::is_class_read(expression, definitions, depth)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                Self::is_class_pointer(&arguments[0], definitions, depth)
                    || Self::is_class_pointer(&arguments[1], definitions, depth)
            }
            SemanticExpressionKind::Local { id, .. } if depth < 4 => match definitions.get(id) {
                Some(definition) => Self::is_class_pointer(definition, definitions, depth + 1),
                None => false,
            },
            _ => false,
        }
    }

    /// 常量地址（rodata / 元数据页）：只由常量与指针算术拼成。
    fn is_constant_address(expression: &SemanticExpression) -> bool {
        !SemanticExpressionWalk::any_ref(expression, &mut |item| match &item.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. } => false,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                !(name.starts_with("ptr.") || name.starts_with("metadata."))
            }
            _ => true,
        })
    }
}

/// 一颗值重新求值时依赖的可变状态。
#[derive(Clone, Debug)]
pub struct ValueDependencies {
    /// 读的内存落在哪些片区；不读内存为 `None`。
    pub memory: StorageRegion,
    pub locals: IndexSet<i32>,
    pub parameters: IndexSet<i32>,
    /// 只当地址基址用的值类型局部：整颗另赋才算改。
    pub addressed_locals: IndexSet<i32>,
    pub addressed_parameters: IndexSet<i32>,
}

impl ValueDependencies {
    pub fn is_invariant(&self) -> bool {
        self.memory == StorageRegion::NONE
            && self.locals.is_empty()
            && self.parameters.is_empty()
            && self.addressed_locals.is_empty()
            && self.addressed_parameters.is_empty()
    }
}

/// 一条语句执行完改掉的状态。
#[derive(Clone, Debug)]
pub struct StatementWrites {
    pub memory: StorageRegion,
    /// 被改的局部：赋值、字段写、作接收者调实例方法、按引用交出。
    pub locals: Vec<i32>,
    /// 其中整颗另赋的。
    pub assigned_locals: Vec<i32>,
    pub parameters: Vec<i32>,
    pub assigned_parameters: Vec<i32>,
}

impl StatementWrites {
    pub fn nothing() -> Self {
        Self {
            memory: StorageRegion::NONE,
            locals: Vec::new(),
            assigned_locals: Vec::new(),
            parameters: Vec::new(),
            assigned_parameters: Vec::new(),
        }
    }

    pub fn is_nothing(&self) -> bool {
        self.memory == StorageRegion::NONE && self.locals.is_empty() && self.parameters.is_empty()
    }

    /// 这条语句执行之后，`value` 重新求值可能已经不是原来那个值。
    pub fn changes(&self, value: &ValueDependencies, unchanged_local: Option<i32>) -> bool {
        if StorageRegions::may_overlap(self.memory, value.memory) {
            return true;
        }

        for local in &self.locals {
            if Some(*local) != unchanged_local && value.locals.contains(local) {
                return true;
            }
        }

        for parameter in &self.parameters {
            if value.parameters.contains(parameter) {
                return true;
            }
        }

        for local in &self.assigned_locals {
            if Some(*local) != unchanged_local && value.addressed_locals.contains(local) {
                return true;
            }
        }

        for parameter in &self.assigned_parameters {
            if value.addressed_parameters.contains(parameter) {
                return true;
            }
        }

        false
    }
}

#[allow(dead_code)]
fn _inlined_accessor_marker(_: &InlinedAccessorPurity) {}
