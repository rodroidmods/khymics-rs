//! Port of `Khymics.Decompiler/Semantics/StackSlotForwarding.Stability.cs` (384 lines).
//!
//! 槽表里的一项说的是「这一格里现在装的就是这个式子的值」；把式子代到后面的读上
//! 必须保证重算得到同一个值、且重算本身不多做事。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::evaluation_effects::EvaluationEffects;
use super::semantic_constants::SemanticConstants;
use super::semantic_value_stability::{SemanticValueStability, StatementWrites, ValueDependencies};
use super::stack_slot_forwarding::{StackSlotForwarding, UniqueReach};
use super::storage_regions::{StorageRegion, StorageRegions};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

/// `IL2CPP_NO_SPILL_VALUE_STABILITY=1`：关掉 `SpillStability`。
pub(crate) fn disabled_spill_value_stability() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| crate::cached_env!("IL2CPP_NO_SPILL_VALUE_STABILITY") == Some("1"))
}

struct UniqueDependents {
    memory: Vec<((i32, i64), StorageRegion)>,
    by_local: HashMap<i32, Vec<(i32, i64)>>,
    by_parameter: HashMap<i32, Vec<(i32, i64)>>,
    by_addressed_local: HashMap<i32, Vec<(i32, i64)>>,
    by_addressed_parameter: HashMap<i32, Vec<(i32, i64)>>,
}

/// 槽式子的稳定性账（C# `SpillStability`）。
///
/// NOTE(port): C# 的 `_dependencies` 按表达式引用相等缓存；Rust 按 `Arc` 分配地址缓存。
pub struct SpillStability {
    stability: SemanticValueStability,
    regions: StorageRegions,
    definitions: indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    frame_locals: RefCell<HashMap<i32, bool>>,
    dependencies: RefCell<HashMap<usize, (Arc<SemanticExpression>, ValueDependencies)>>,
    stale: RefCell<HashSet<(i32, i64)>>,
    unique: RefCell<Option<Arc<UniqueDependents>>>,
}

impl SpillStability {
    pub fn new(
        method: &SemanticMethod,
        definitions: indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: HashMap<i32, bool>,
    ) -> Self {
        let stability = SemanticValueStability::new(method);
        // 若本方法把帧地址交给了调用、写入堆/Span 或取址逃逸，未知指针可能指回本帧。
        let unknown_region =
            if Self::method_escapes_frame_address(method, &definitions, &frame_locals) {
                StorageRegion::ANY
            } else {
                StorageRegion::OUTSIDE
            };
        let defs_for_pred = definitions.clone();
        let cache_snapshot = frame_locals.clone();
        let regions = StorageRegions::new(
            definitions.clone(),
            Some(Arc::new(move |local: i32| {
                let mut cache = cache_snapshot.clone();
                StackSlotForwarding::is_frame_slot((local, 0), &defs_for_pred, &mut cache)
            })),
            unknown_region,
        );
        Self {
            stability,
            regions,
            definitions,
            frame_locals: RefCell::new(frame_locals),
            dependencies: RefCell::new(HashMap::new()),
            stale: RefCell::new(HashSet::new()),
            unique: RefCell::new(None),
        }
    }

    fn is_own_frame(&self, local: i32) -> bool {
        let mut cache = self.frame_locals.borrow_mut();
        StackSlotForwarding::is_frame_slot((local, 0), &self.definitions, &mut cache)
    }

    fn method_escapes_frame_address(
        method: &SemanticMethod,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &HashMap<i32, bool>,
    ) -> bool {
        fn is_frame_slot(
            slot: (i32, i64),
            definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
            cache: &mut HashMap<i32, bool>,
        ) -> bool {
            let SemanticExpressionKind::Local { id, .. } = slot_local(slot.0) else {
                return false;
            };
            let _ = id;
            StackSlotForwarding::is_frame_slot(slot, definitions, cache)
        }
        fn slot_local(id: i32) -> SemanticExpressionKind {
            SemanticExpressionKind::Local {
                id,
                preferred_name: None,
                ssa_identity: 0,
            }
        }
        fn is_frame_expr(
            expr: &SemanticExpression,
            definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
            cache: &mut HashMap<i32, bool>,
        ) -> bool {
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    is_frame_slot((*id, 0), definitions, cache)
                }
                SemanticExpressionKind::Binary { operator, left, .. }
                    if matches!(operator.as_ref(), "+" | "-")
                        && matches!(&left.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &left.kind else {
                        unreachable!()
                    };
                    is_frame_slot((*id, 0), definitions, cache)
                }
                SemanticExpressionKind::AddressOf { .. } => true,
                _ => false,
            }
        }
        fn is_frame_store_target(
            store: &SemanticStatement,
            definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
            cache: &mut HashMap<i32, bool>,
        ) -> bool {
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                value_count,
                ..
            } = &store.kind
            else {
                return false;
            };
            if arguments.len() < 2 {
                return false;
            }
            if name.as_ref() == "store.unknown" {
                return is_frame_expr(&arguments[1], definitions, cache);
            }
            let addr_index = if *value_count > 0 && (*value_count as usize) < arguments.len() {
                *value_count as usize
            } else if arguments.len() >= 3
                && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
            {
                arguments.len() - 2
            } else {
                arguments.len() - 1
            };
            is_frame_expr(&arguments[addr_index], definitions, cache)
        }

        let mut cache = frame_locals.clone();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            // 帧地址作为值存进非本帧的堆/外部内存：未知指针此后可指回本帧。
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && !arguments.is_empty()
                && is_frame_expr(&arguments[0], definitions, &mut cache)
                && !is_frame_store_target(statement, definitions, &mut cache)
            {
                return true;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                && is_frame_expr(value, definitions, &mut cache)
            {
                return true;
            }
            if SemanticExpressionWalk::any_statement(statement, &mut |expr| {
                matches!(
                    expr.kind,
                    SemanticExpressionKind::AddressOf { .. }
                        | SemanticExpressionKind::StackAlloc { .. }
                )
            }) {
                return true;
            }
        }
        false
    }

    /// 式子里没有写内存的求值：重算不多做事。C# `IsReevaluable`。
    pub fn is_reevaluable(value: &SemanticExpression) -> bool {
        !SemanticExpressionWalk::any_ref(value, &mut |node| {
            EvaluationEffects::writes_memory(node)
        })
    }

    pub fn writes_at(&self, block: i32, index: i32) -> StatementWrites {
        self.stability.writes_at(block, index, &self.regions)
    }

    /// 这一格的式子在某个点上失效过。
    pub fn went_stale(&self, slot: (i32, i64)) -> bool {
        self.stale.borrow().contains(&slot)
    }

    pub fn dependencies_of(&self, value: &Arc<SemanticExpression>) -> ValueDependencies {
        let key = Arc::as_ptr(value) as usize;
        if let Some((_, known)) = self.dependencies.borrow().get(&key) {
            return known.clone();
        }
        let known = self.stability.dependencies_of(
            value,
            &self.regions,
            Some(&|node| self.tracked_by_offset(node)),
        );
        self.dependencies
            .borrow_mut()
            .insert(key, (value.clone(), known.clone()));
        known
    }

    fn tracked_by_offset(&self, node: &SemanticExpression) -> bool {
        matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown"))
            && StackSlotForwarding::try_load_location(node, &self.definitions)
                .is_some_and(|(local, _, _)| self.is_own_frame(local))
    }

    /// 同块槽表（含继承来的）：拿掉这条语句之后已经不是原值的项。
    pub fn drop_changed(
        &self,
        writes: &StatementWrites,
        slots: &mut HashMap<(i32, i64), Arc<SemanticExpression>>,
        unchanged_local: Option<i32>,
    ) {
        if writes.is_nothing() || slots.is_empty() {
            return;
        }
        let changed: Vec<(i32, i64)> = slots
            .iter()
            .filter(|(_, value)| writes.changes(&self.dependencies_of(value), unchanged_local))
            .map(|(slot, _)| *slot)
            .collect();
        for slot in changed {
            slots.remove(&slot);
            self.stale.borrow_mut().insert(slot);
        }
    }

    /// 借用值表的 `drop_changed`：不把每个槽值重包成 `Arc`，按表达式本身算依赖。
    pub fn drop_changed_values(
        &self,
        writes: &StatementWrites,
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        unchanged_local: Option<i32>,
    ) {
        if writes.is_nothing() || slots.is_empty() {
            return;
        }
        let changed: Vec<(i32, i64)> = slots
            .iter()
            .filter(|(_, value)| {
                let dependencies = self.stability.dependencies_of(
                    value,
                    &self.regions,
                    Some(&|node| self.tracked_by_offset(node)),
                );
                writes.changes(&dependencies, unchanged_local)
            })
            .map(|(slot, _)| *slot)
            .collect();
        for slot in changed {
            slots.remove(&slot);
            self.stale.borrow_mut().insert(slot);
        }
    }

    /// unique 表：这条语句之后式子已经不是原值的槽标成 Other。
    pub fn mark_changed(
        &self,
        writes: &StatementWrites,
        unique: &HashMap<(i32, i64), Arc<SemanticExpression>>,
        reach: &mut HashMap<(i32, i64), UniqueReach>,
        unchanged_local: Option<i32>,
    ) {
        if writes.is_nothing() || unique.is_empty() {
            return;
        }
        let dependents = self.unique_dependents(unique);

        let mark = |slot: (i32, i64), reach: &mut HashMap<(i32, i64), UniqueReach>| {
            if reach.get(&slot).copied().unwrap_or(UniqueReach::Untouched) == UniqueReach::Unique {
                reach.insert(slot, UniqueReach::Other);
                self.stale.borrow_mut().insert(slot);
            }
        };

        if writes.memory != StorageRegion::NONE {
            for (slot, region) in &dependents.memory {
                if StorageRegions::may_overlap(writes.memory, *region) {
                    mark(*slot, reach);
                }
            }
        }
        for local in &writes.locals {
            if Some(*local) != unchanged_local {
                if let Some(slots) = dependents.by_local.get(local) {
                    for &slot in slots {
                        mark(slot, reach);
                    }
                }
            }
        }
        for parameter in &writes.parameters {
            if let Some(slots) = dependents.by_parameter.get(parameter) {
                for &slot in slots {
                    mark(slot, reach);
                }
            }
        }
        for local in &writes.assigned_locals {
            if Some(*local) != unchanged_local {
                if let Some(slots) = dependents.by_addressed_local.get(local) {
                    for &slot in slots {
                        mark(slot, reach);
                    }
                }
            }
        }
        for parameter in &writes.assigned_parameters {
            if let Some(slots) = dependents.by_addressed_parameter.get(parameter) {
                for &slot in slots {
                    mark(slot, reach);
                }
            }
        }
    }

    fn unique_dependents(
        &self,
        unique: &HashMap<(i32, i64), Arc<SemanticExpression>>,
    ) -> Arc<UniqueDependents> {
        if let Some(known) = self.unique.borrow().as_ref() {
            return known.clone();
        }
        let mut dependents = UniqueDependents {
            memory: Vec::new(),
            by_local: HashMap::new(),
            by_parameter: HashMap::new(),
            by_addressed_local: HashMap::new(),
            by_addressed_parameter: HashMap::new(),
        };
        fn note(
            readers: &mut HashMap<i32, Vec<(i32, i64)>>,
            ids: &indexmap::IndexSet<i32>,
            slot: (i32, i64),
        ) {
            for id in ids {
                readers.entry(*id).or_default().push(slot);
            }
        }
        for (slot, value) in unique {
            let dependencies = self.dependencies_of(value);
            if dependencies.memory != StorageRegion::NONE {
                dependents.memory.push((*slot, dependencies.memory));
            }
            note(&mut dependents.by_local, &dependencies.locals, *slot);
            note(
                &mut dependents.by_parameter,
                &dependencies.parameters,
                *slot,
            );
            note(
                &mut dependents.by_addressed_local,
                &dependencies.addressed_locals,
                *slot,
            );
            note(
                &mut dependents.by_addressed_parameter,
                &dependencies.addressed_parameters,
                *slot,
            );
        }
        let dependents = Arc::new(dependents);
        *self.unique.borrow_mut() = Some(dependents.clone());
        dependents
    }

    /// 这条语句求值中，有没有写内存的求值排在一处可能读槽的地方前面。
    pub fn writes_before_slot_read(
        &self,
        statement: &SemanticStatement,
        slots: &HashMap<(i32, i64), SemanticExpression>,
    ) -> bool {
        let own_base: Option<&SemanticExpression> = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let basis = store_base_index(arguments);
                if basis < arguments.len()
                    && matches!(arguments[basis].kind, SemanticExpressionKind::Local { .. })
                {
                    Some(&arguments[basis])
                } else {
                    None
                }
            }
            _ => None,
        };
        let mut written = false;
        let mut hit = false;
        SemanticExpressionWalk::for_each_root(statement, &mut |root| {
            if hit {
                return;
            }
            if own_base.is_some_and(|base| base == root) {
                return;
            }
            if self.visit_writes_before_read(root, slots, &mut written) {
                hit = true;
            }
        });
        hit
    }

    fn visit_writes_before_read(
        &self,
        node: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        written: &mut bool,
    ) -> bool {
        // lambda 的体不在这条语句里执行。
        if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
            return false;
        }
        let mut hit = false;
        for_each_child_ordered(node, &mut |child| {
            if self.visit_writes_before_read(child, slots, written) {
                hit = true;
                return true;
            }
            false
        });
        if hit {
            return true;
        }
        if *written && let SemanticExpressionKind::Local { id, .. } = &node.kind {
            let mut cache = self.frame_locals.borrow_mut();
            let is_frame =
                StackSlotForwarding::is_frame_slot((*id, 0), &self.definitions, &mut cache);
            if is_frame || slots.keys().any(|slot| slot.0 == *id) {
                return true;
            }
        }
        *written |= EvaluationEffects::writes_memory(node);
        false
    }

    /// 式子在这几块从头执行到尾之后还是原来那个值。
    pub fn survives_blocks(
        &self,
        value: &Arc<SemanticExpression>,
        blocks: &[SemanticBlock],
    ) -> bool {
        if !Self::is_reevaluable(value) {
            return false;
        }
        let dependencies = self.dependencies_of(value);
        if dependencies.is_invariant() {
            return true;
        }
        for block in blocks {
            for index in 0..block.statements.len() {
                if self
                    .writes_at(block.id, index as i32)
                    .changes(&dependencies, None)
                {
                    return false;
                }
            }
        }
        true
    }
}

fn store_base_index(arguments: &[SemanticExpression]) -> usize {
    let displaced = arguments.len() >= 3
        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
    arguments.len() - if displaced { 2 } else { 1 }
}

/// 按 C# 子序（Call 为 receiver、arguments、sret、hidden）借用遍历直接子表达式；
/// 回调返回 true 时提前停止，返回 true 表示被短路。
fn for_each_child_ordered<'a>(
    expression: &'a SemanticExpression,
    visit: &mut impl FnMut(&'a SemanticExpression) -> bool,
) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            visit(left) || visit(right)
        }
        SemanticExpressionKind::Unary { operand, .. } => visit(operand),
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            structure_return,
            hidden_method_info,
            ..
        } => {
            if let Some(receiver) = receiver
                && visit(receiver)
            {
                return true;
            }
            for argument in arguments.iter() {
                if visit(argument) {
                    return true;
                }
            }
            if let Some(sret) = structure_return
                && visit(sret)
            {
                return true;
            }
            if let Some(hidden) = hidden_method_info
                && visit(hidden)
            {
                return true;
            }
            false
        }
        SemanticExpressionKind::Field { receiver, .. } => match receiver {
            Some(receiver) => visit(receiver),
            None => false,
        },
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            if visit(array) || visit(index) {
                return true;
            }
            if let Some(second) = second
                && visit(second)
            {
                return true;
            }
            for extra in extra_indices.iter() {
                if visit(extra) {
                    return true;
                }
            }
            false
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            for argument in arguments.iter() {
                if visit(argument) {
                    return true;
                }
            }
            if let Some(sret) = structure_return
                && visit(sret)
            {
                return true;
            }
            for register in float_registers.iter() {
                if visit(register) {
                    return true;
                }
            }
            false
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                if visit(argument) {
                    return true;
                }
            }
            false
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            if visit(length) {
                return true;
            }
            for extra in extra_lengths.iter() {
                if visit(extra) {
                    return true;
                }
            }
            for element in elements.iter() {
                if visit(element) {
                    return true;
                }
            }
            false
        }
        SemanticExpressionKind::Await { expression } => visit(expression),
        SemanticExpressionKind::Dereference { pointer } => visit(pointer),
        SemanticExpressionKind::AddressOf { target } => visit(target),
        SemanticExpressionKind::StackAlloc { count, .. } => visit(count),
        _ => false,
    }
}
