//! Port of `Khymics.Decompiler/Semantics/SharedGenericSlotFolding.cs` (1297 lines).
//!
//! 完整泛型共享给开放 `T` 开栈的那一套：
//! `size = klass->stack_slot_size`（`il2cpp_codegen_sizeof`，
//! 2022+ 才有这个域）、`alloca(align(size))`、
//! `memcpy` / `memset`，以及
//! `(int32)klass->byval_arg.valuetype < 0 ? slot : *slot`。
//!
//! 位移全部来自画像，不是写死的 252 / 40。2020/2021 没有
//! `stack_slot_size` 时整趟不做——那两代的 252 是
//! `actual_size`，套上去会把别的字段收错。
//!
//! 源码里没有这次按字节搬，就是 `T tmp = a; a = b; b = tmp`。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::allocation_ctor_folding::try_parse_type_usage_name;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IStaticFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

type Assignments = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `record struct SharedGenericSlotFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct SharedGenericSlotFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct SharedGenericSlotFolding;

#[derive(Clone)]
struct OpenCall {
    block_id: i32,
    index: usize,
    call: Arc<SemanticExpression>,
    slot: Option<i32>,
}

#[derive(Clone)]
struct SlotCopy {
    block_id: i32,
    index: usize,
    destination: Option<i32>,
    source: Arc<SemanticExpression>,
    source_slot: Option<i32>,
}

impl SharedGenericSlotFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> SharedGenericSlotFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::SHARED_GENERIC) {
            return SharedGenericSlotFoldingResult {
                method,
                folded: 0,
            };
        }
        let size_offset: i64 = match lookup.and_then(|l| l.class_stack_slot_size_displacement()) {
            Some(stack_slot) if stack_slot > 0 => stack_slot,
            _ => match lookup.and_then(|l| l.class_instance_size_displacement()) {
                Some(inst_size) if inst_size > 0 && Self::is_open_shared_method(&method) => {
                    inst_size
                }
                _ => -1,
            },
        };
        if size_offset <= 0 && !Self::is_open_shared_method(&method) {
            return SharedGenericSlotFoldingResult { method, folded: 0 };
        }

        let assignments = SemanticDefinitions::collect(&method);
        let size_locals = if size_offset > 0 {
            Self::collect_size_locals(&method, &assignments, size_offset)
        } else {
            HashSet::new()
        };
        if size_locals.is_empty() && !Self::is_open_shared_method(&method) {
            return SharedGenericSlotFoldingResult { method, folded: 0 };
        }
        let aligned_locals = if size_offset > 0 {
            Self::collect_aligned_locals(&method, &assignments, &size_locals, size_offset)
        } else {
            HashSet::new()
        };
        let mut slot_locals = if size_offset > 0 {
            Self::collect_slot_locals(
                &method,
                &assignments,
                &size_locals,
                &aligned_locals,
                size_offset,
            )
        } else {
            HashSet::new()
        };
        if Self::is_open_shared_method(&method) {
            // 完全共享泛型体里 clang 常把固定指针宽度的 alloca（如 `align(8) = 16`）常量折叠为 `sp - 16`，
            // 不再出现 `klass->stack_slot_size` 读；开放泛型返回调用的 `StructureReturn` 缓冲局部仍是同一种 alloca 返回槽。
            for statement in method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                if let Some(call) = Self::try_call(statement)
                    && Self::is_open_generic_return(&call)
                    && let Some(ret_slot) = Self::structure_return_local(&call)
                    && let Some(ret_def) = assignments.get(&ret_slot)
                    && Self::is_constant_stack_alloca(ret_def, &assignments)
                {
                    slot_locals.insert(ret_slot);
                }
            }
        }

        if slot_locals.is_empty() {
            return SharedGenericSlotFoldingResult { method, folded: 0 };
        }

        let mut calls = Self::collect_open_calls(&method, &assignments, &slot_locals);
        let copies = Self::collect_copies(
            &method,
            &assignments,
            &slot_locals,
            &size_locals,
            size_offset,
        );
        if calls.is_empty() && copies.is_empty() {
            return SharedGenericSlotFoldingResult { method, folded: 0 };
        }

        Self::pair_calls_to_slots(&method, &mut calls, &slot_locals);
        let mut values = Self::bind_slot_values(&calls, &copies, &assignments);
        // 只给每处用法都认得的块开局部：地址被当成值存进内存（多半是调用的栈上实参区：UniTask 的 GetAwaiter<T1, …> 把十几块的地址存进出参区
        // 交给 WhenAll），或者改写之后块指针还留在别处（经它读字段的 `块.Item1`），那边读的还是这块栈，往局部里的赋值没人读、被当死代码删掉，
        // 数据流就断了。改写一遍、查出这样的块、去掉它们的局部再来。
        let mut excluded: HashSet<i32> = HashSet::new();
        for _round in 0..8 {
            for slot in excluded.iter() {
                values.shift_remove(slot);
            }

            if values.is_empty() {
                return SharedGenericSlotFoldingResult { method, folded: 0 };
            }

            let (rewritten, folded) = Self::fold(
                &method,
                &values,
                &calls,
                &copies,
                &slot_locals,
                &size_locals,
                size_offset,
                &assignments,
            );
            let value_keys: Vec<i32> = values.keys().copied().collect();
            let leaked = Self::leaked_slots(&method, &rewritten, &value_keys, &slot_locals);
            if leaked.is_empty() {
                if folded == 0 {
                    return SharedGenericSlotFoldingResult { method, folded: 0 };
                }
                return SharedGenericSlotFoldingResult {
                    method: SemanticReachability::keep_reachable(&method, &rewritten),
                    folded,
                };
            }

            excluded.extend(leaked);
        }

        SharedGenericSlotFoldingResult { method, folded: 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn fold(
        method: &SemanticMethod,
        values: &IndexMap<i32, Arc<SemanticExpression>>,
        calls: &[OpenCall],
        copies: &[SlotCopy],
        slot_locals: &HashSet<i32>,
        size_locals: &HashSet<i32>,
        size_offset: i64,
        assignments: &Assignments,
    ) -> (IndexMap<i32, SemanticBlock>, i32) {
        let phis = Self::collect_value_phis(method, assignments, slot_locals, values);
        let mut next_local = Self::next_local_id(method);
        let mut homes: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (slot, value) in values.iter() {
            // 不起名字：`t<块号>` 这种临时名一旦写进去，发射时就照它印（`T t1057 = awaiter.GetResult()`），按来源起名（result）的机会就没了。
            homes.insert(
                *slot,
                Arc::new(SemanticExpression::local(
                    next_local,
                    None,
                    value.ty.clone(),
                    value.evidence.clone(),
                )),
            );
            next_local += 1;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        for block in method.blocks.iter() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if Self::is_slot_init(
                    statement,
                    assignments,
                    slot_locals,
                    size_locals,
                    size_offset,
                ) {
                    folded += 1;
                    changed = true;
                    continue;
                }

                if let Some(copy) = Self::try_copy(copies, block.id, index)
                    && let Some(copied) = Self::try_slot_value(
                        copy.source_slot.unwrap_or(-1),
                        &copy.source,
                        values,
                        &homes,
                        &phis,
                    )
                {
                    if let Some(dest) = copy.destination
                        && let Some(dest_home) = homes.get(&dest)
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: dest_home.clone(),
                                value: copied,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }

                    statements.push(statement.clone());
                    continue;
                }

                if let Some(open) = Self::try_open_call(calls, block.id, index)
                    && let Some(written) = open.slot
                    && let Some(call_home) = homes.get(&written)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: call_home.clone(),
                            value: Self::call_without_structure_return(&open.call),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    continue;
                }

                if Self::is_value_phi_assign(statement, &phis) {
                    folded += 1;
                    changed = true;
                    continue;
                }

                if let SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } = &statement.kind
                    && let Some(join) =
                        Self::try_value_type_select_join(method, *true_block, *false_block, &phis)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch { target_block: join },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    continue;
                }

                let replaced =
                    Self::replace_slot_reads(statement, slot_locals, &homes, &phis, assignments);
                if replaced != *statement {
                    statements.push(replaced);
                    folded += 1;
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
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

        (rewritten, folded)
    }

    /// 改写之后块指针还出现在别处的块：除了块地址自己的定义（以及以它为基址的下一块 alloca），任何还提到它的语句都说明这块栈仍被直接读写。
    fn leaked_slots(
        method: &SemanticMethod,
        rewritten: &IndexMap<i32, SemanticBlock>,
        homed: &[i32],
        slot_locals: &HashSet<i32>,
    ) -> HashSet<i32> {
        let watched: HashSet<i32> = homed.iter().copied().collect();
        let mut leaked: HashSet<i32> = HashSet::new();
        for block in method.blocks.iter() {
            let statements: &[SemanticStatement] = match rewritten.get(&block.id) {
                Some(rewritten_block) => &rewritten_block.statements,
                None => &block.statements,
            };
            for statement in statements {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && slot_locals.contains(id)
                {
                    continue;
                }

                for local in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind
                        && watched.contains(id)
                    {
                        leaked.insert(*id);
                    }
                }
            }
        }

        leaked
    }

    fn collect_size_locals(
        method: &SemanticMethod,
        assignments: &Assignments,
        size_offset: i64,
    ) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && Self::is_size_of(value, assignments, size_offset)
            {
                locals.insert(*id);
            }
        }
        locals
    }

    fn collect_aligned_locals(
        method: &SemanticMethod,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && Self::is_aligned_size(value, assignments, size_locals, size_offset)
            {
                locals.insert(*id);
            }
        }
        locals
    }

    fn collect_slot_locals(
        method: &SemanticMethod,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        aligned_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> HashSet<i32> {
        let mut slots: HashSet<i32> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for statement in method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && !slots.contains(id)
                    && Self::is_slot_address(
                        value,
                        assignments,
                        size_locals,
                        aligned_locals,
                        size_offset,
                    )
                {
                    slots.insert(*id);
                    changed = true;
                }
            }
        }
        slots
    }

    fn collect_open_calls(
        method: &SemanticMethod,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
    ) -> Vec<OpenCall> {
        let mut calls: Vec<OpenCall> = Vec::new();
        for block in method.blocks.iter() {
            for index in 0..block.statements.len() {
                let Some(call) = Self::try_call(&block.statements[index]) else {
                    continue;
                };
                if !Self::is_open_generic_return(&call) {
                    continue;
                }

                let mut slot: Option<i32> = None;
                if let SemanticExpressionKind::Call {
                    structure_return: Some(structure),
                    ..
                } = &call.kind
                    && let Some(written) = Self::try_slot(structure, assignments, slot_locals)
                {
                    slot = Some(written);
                }

                calls.push(OpenCall {
                    block_id: block.id,
                    index,
                    call,
                    slot,
                });
            }
        }
        calls
    }

    fn collect_copies(
        method: &SemanticMethod,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> Vec<SlotCopy> {
        let mut copies: Vec<SlotCopy> = Vec::new();
        for block in method.blocks.iter() {
            for index in 0..block.statements.len() {
                let Some((dest, source, size)) = Self::try_memcpy(&block.statements[index]) else {
                    continue;
                };
                if !Self::is_size_operand(&size, assignments, size_locals, size_offset) {
                    continue;
                }

                let dest_slot = Self::try_slot(&dest, assignments, slot_locals);
                let source_slot = Self::try_slot(&source, assignments, slot_locals);
                if dest_slot.is_none() && source_slot.is_none() {
                    continue;
                }

                copies.push(SlotCopy {
                    block_id: block.id,
                    index,
                    destination: dest_slot,
                    source,
                    source_slot,
                });
            }
        }
        copies
    }

    fn pair_calls_to_slots(
        method: &SemanticMethod,
        calls: &mut Vec<OpenCall>,
        slot_locals: &HashSet<i32>,
    ) {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        for index in 0..calls.len() {
            if calls[index].slot.is_some() {
                continue;
            }
            let call = calls[index].clone();
            if let Some(slot) =
                Self::try_nearest_slot_read(method, &blocks, &call, calls, slot_locals)
            {
                calls[index].slot = Some(slot);
            }
        }
    }

    fn try_nearest_slot_read(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        call: &OpenCall,
        calls: &[OpenCall],
        slot_locals: &HashSet<i32>,
    ) -> Option<i32> {
        let assignments = SemanticDefinitions::collect(method);
        let mut pending: VecDeque<(i32, usize)> = VecDeque::new();
        let mut seen: HashSet<(i32, usize)> = HashSet::new();
        let mut matched_slots: HashSet<i32> = HashSet::new();
        let mut written_slots: HashSet<i32> = HashSet::new();

        if !seen.contains(&(call.block_id, call.index + 1)) {
            pending.push_back((call.block_id, call.index + 1));
        }
        while let Some((block_id, index)) = pending.pop_front() {
            if !seen.insert((block_id, index)) {
                continue;
            }
            let Some(block) = blocks.get(&block_id) else {
                continue;
            };

            if index >= block.statements.len() {
                let successors: Vec<i32> = match block.statements.last().map(|s| &s.kind) {
                    Some(SemanticStatementKind::Branch { target_block }) => {
                        vec![*target_block]
                    }
                    Some(SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    }) => vec![*true_block, *false_block],
                    _ => Vec::new(),
                };
                for successor in successors {
                    if !seen.contains(&(successor, 0)) {
                        pending.push_back((successor, 0));
                    }
                }
                continue;
            }

            if calls.iter().any(|other| {
                other.block_id == block_id
                    && other.index == index
                    && !Arc::ptr_eq(&other.call, &call.call)
            }) {
                continue;
            }

            let statement = &block.statements[index];
            if let Some((dst, source, _size)) = Self::try_memcpy(statement) {
                if let Some(from) = Self::try_slot(&source, &assignments, slot_locals)
                    && !written_slots.contains(&from)
                {
                    matched_slots.insert(from);
                    continue;
                }

                if let Some(written_dst) = Self::try_slot(&dst, &assignments, slot_locals) {
                    written_slots.insert(written_dst);
                }
            }

            if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                let read = Self::try_slot_read(value, &assignments, slot_locals)
                    .or_else(|| Self::try_slot(value, &assignments, slot_locals));
                if let Some(read) = read
                    && !written_slots.contains(&read)
                {
                    matched_slots.insert(read);
                    continue;
                }
            }

            if !seen.contains(&(block_id, index + 1)) {
                pending.push_back((block_id, index + 1));
            }
        }

        // 只有在所有可达后继路径上唯一汇合到同一个未被改写的槽位时才认；多分支遇到不同槽位绝不猜。
        if matched_slots.len() == 1 {
            matched_slots.into_iter().next()
        } else {
            None
        }
    }

    fn bind_slot_values(
        calls: &[OpenCall],
        copies: &[SlotCopy],
        assignments: &Assignments,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for call in calls {
            if let Some(slot) = call.slot {
                values.insert(slot, Self::call_without_structure_return(&call.call));
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for copy in copies {
                let Some(dest) = copy.destination else {
                    continue;
                };
                if values.contains_key(&dest) {
                    continue;
                }

                if let Some(source) = copy.source_slot
                    && let Some(bound) = values.get(&source).cloned()
                {
                    values.insert(dest, bound);
                    changed = true;
                    continue;
                }

                if copy.source_slot.is_none() {
                    values.insert(dest, Self::unwrap(&copy.source, assignments));
                    changed = true;
                }
            }
        }

        values
    }

    fn collect_value_phis(
        method: &SemanticMethod,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
        values: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<i32, i32> {
        let mut writes: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                writes.entry(*id).or_default().push(value.clone());
            }
        }

        let mut phis: HashMap<i32, i32> = HashMap::new();
        for (id, defs) in writes.iter() {
            if slot_locals.contains(id) {
                continue;
            }

            let mut slot: Option<i32> = None;
            let mut matches = true;
            for def in defs {
                let Some(read) = Self::try_slot_read(def, assignments, slot_locals)
                    .or_else(|| Self::try_slot(def, assignments, slot_locals))
                else {
                    matches = false;
                    break;
                };

                if let Some(current) = slot
                    && current != read
                {
                    matches = false;
                    break;
                }

                slot = Some(read);
            }

            if matches
                && let Some(bound) = slot
                && values.contains_key(&bound)
                && !defs.is_empty()
            {
                phis.insert(*id, bound);
            }
        }

        phis
    }

    fn replace_slot_reads(
        statement: &SemanticStatement,
        slot_locals: &HashSet<i32>,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phis: &HashMap<i32, i32>,
        assignments: &Assignments,
    ) -> SemanticStatement {
        SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(phi_slot) = phis.get(id)
                    && let Some(phi_home) = homes.get(phi_slot)
                {
                    return phi_home.clone();
                }

                if let Some(slot) = Self::try_slot_read(&expression, assignments, slot_locals)
                    && let Some(home) = homes.get(&slot)
                {
                    return home.clone();
                }

                if let Some(constructed) =
                    Self::is_buffer_ctor(&expression, assignments, slot_locals, homes)
                    && let Some(ctor_home) = homes.get(&constructed)
                {
                    return ctor_home.clone();
                }

                expression
            },
            false,
        )
    }

    fn is_buffer_ctor(
        expression: &SemanticExpression,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i32> {
        match &expression.kind {
            // 绝不可抹除真实的用户/BCL 单参构造（如 `new Box<T>(item)`、`new Nullable<T>(item)`）：
            // 仅当被构造类型本身是开放类型形参/FGS 占位或与槽位主值完全同型（ABI 复制包装）时才剥离。
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } if arguments.len() == 1 => {
                let candidate_slot = Self::try_slot(&arguments[0], assignments, slot_locals)?;
                let home = homes.get(&candidate_slot)?;
                if Self::is_same_or_buffer_wrapper_type(object_type, &home.ty) {
                    Some(candidate_slot)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Call {
                method: Some(method_key),
                display_name,
                arguments,
                ..
            } if display_name.as_ref() == ".ctor" && arguments.len() == 1 => {
                let ctor_slot = Self::try_slot(&arguments[0], assignments, slot_locals)?;
                let ctor_home = homes.get(&ctor_slot)?;
                if Self::is_same_or_buffer_wrapper_type(&method_key.declaring_type, &ctor_home.ty) {
                    Some(ctor_slot)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.is_empty() && matches!(display_name.as_ref(), ".ctor" | "ctor") => {
                let inst_slot = Self::try_slot(receiver, assignments, slot_locals)?;
                let inst_home = homes.get(&inst_slot)?;
                let ok = match method {
                    None => true,
                    Some(method_key) => Self::is_same_or_buffer_wrapper_type(
                        &method_key.declaring_type,
                        &inst_home.ty,
                    ),
                };
                if ok { Some(inst_slot) } else { None }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "box") && arguments.len() >= 2 => {
                // NOTE(port): `RuntimeOperation.Box` 在 Rust IR 无 Operation 字段
                // （SemanticExpressionKind::RuntimeIntrinsic 的 TODO(port)），以 intrinsic_kind 的 Box 分类承担。
                let is_box = matches!(
                    expression.intrinsic_kind(),
                    Some(khymics_core::ir::SemanticIntrinsicKind::Box)
                ) || expression.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::Box);
                if is_box || Self::is_type_info(&arguments[0], assignments) {
                    Self::try_slot(&arguments[1], assignments, slot_locals)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn is_same_or_buffer_wrapper_type(
        constructed_type: &TypeKey,
        home_type: &TypeConstraint,
    ) -> bool {
        if SharedGenericUseFolding::is_type_parameter(constructed_type)
            || FullySharedGenericAbi::is_fully_shared_generic_type(constructed_type)
        {
            return true;
        }

        let home_key: Option<TypeKey> = match home_type {
            TypeConstraint::ManagedReference { ty: Some(r), .. } => Some(r.clone()),
            TypeConstraint::ManagedReference { ty: None, .. } => None,
            TypeConstraint::ManagedValue { ty: v, .. } => Some(v.clone()),
            TypeConstraint::Enum { ty: e, .. } => Some(e.clone()),
            _ => None,
        };
        match home_key {
            Some(expected) => !expected.name.is_empty() && constructed_type == &expected,
            None => false,
        }
    }

    fn is_slot_init(
        statement: &SemanticStatement,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        let value: Option<&SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value),
            SemanticStatementKind::Assign { value, .. } => Some(value),
            _ => None,
        };
        let Some(value) = value else {
            return false;
        };
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "call.memset" | "memset")
            && arguments.len() >= 3
        {
            return Self::try_slot(&arguments[0], assignments, slot_locals).is_some()
                && Self::is_size_operand(&arguments[2], assignments, size_locals, size_offset);
        }
        false
    }

    fn try_value_type_select_join(
        method: &SemanticMethod,
        true_block: i32,
        false_block: i32,
        phis: &HashMap<i32, i32>,
    ) -> Option<i32> {
        if phis.is_empty() {
            return None;
        }

        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let true_join = Self::arm_is_only_value_phis(&blocks, true_block, phis)?;
        let false_join = Self::arm_is_only_value_phis(&blocks, false_block, phis)?;
        if true_join != false_join {
            return None;
        }
        Some(true_join)
    }

    fn arm_is_only_value_phis(
        blocks: &IndexMap<i32, SemanticBlock>,
        entry: i32,
        phis: &HashMap<i32, i32>,
    ) -> Option<i32> {
        let join = SemanticReachability::converge(blocks, entry);
        let mut current = entry;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) && current != join {
            let block = blocks.get(&current)?;
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::Branch { .. }) {
                    continue;
                }
                if !Self::is_value_phi_assign(statement, phis) {
                    return None;
                }
            }

            let successors = SemanticReachability::statement_successors(block);
            if successors.len() != 1 {
                return None;
            }
            current = successors[0];
        }

        if current == join { Some(join) } else { None }
    }

    fn is_value_phi_assign(statement: &SemanticStatement, phis: &HashMap<i32, i32>) -> bool {
        matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if phis.contains_key(id))
        )
    }

    fn try_slot_value(
        source_slot: i32,
        source: &Arc<SemanticExpression>,
        values: &IndexMap<i32, Arc<SemanticExpression>>,
        homes: &HashMap<i32, Arc<SemanticExpression>>,
        phis: &HashMap<i32, i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if source_slot >= 0
            && let Some(home) = homes.get(&source_slot)
        {
            return Some(home.clone());
        }

        if let SemanticExpressionKind::Local { id, .. } = &source.kind
            && let Some(phi) = phis.get(id)
            && let Some(phi_home) = homes.get(phi)
        {
            return Some(phi_home.clone());
        }

        if source_slot >= 0
            && let Some(bound) = values.get(&source_slot)
        {
            return Some(bound.clone());
        }

        if source_slot >= 0 {
            None
        } else {
            Some(source.clone())
        }
    }

    fn try_copy(copies: &[SlotCopy], block_id: i32, index: usize) -> Option<SlotCopy> {
        copies
            .iter()
            .find(|copy| copy.block_id == block_id && copy.index == index)
            .cloned()
    }

    fn try_open_call(calls: &[OpenCall], block_id: i32, index: usize) -> Option<OpenCall> {
        calls
            .iter()
            .find(|call| call.block_id == block_id && call.index == index)
            .cloned()
    }

    fn is_constant_stack_alloca(
        expression: &SemanticExpression,
        assignments: &Assignments,
    ) -> bool {
        let mut current: Arc<SemanticExpression> = Arc::new(expression.clone());
        let mut saw_subtract = false;
        for _depth in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "-"
                    && SemanticConstants::try_int64(right).is_some_and(|amount| amount > 0) =>
                {
                    saw_subtract = true;
                    current = left.clone();
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.subtract"
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1])
                        .is_some_and(|amount| amount > 0) =>
                {
                    saw_subtract = true;
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } => {
                    if matches!(preferred_name.as_deref(), Some("sp") | Some("wsp")) {
                        return saw_subtract;
                    }
                    if let Some(defined) = assignments.get(id) {
                        current = defined.clone();
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    fn is_size_of(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_offset: i64,
    ) -> bool {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() >= 2
        {
            return Self::is_type_info(&arguments[0], assignments)
                && SemanticConstants::try_int64(&arguments[1]) == Some(size_offset);
        }
        false
    }

    fn is_aligned_size(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "&"
        {
            return (Self::is_alignment_mask_operand(right)
                && Self::is_size_plus_padding(left, assignments, size_locals, size_offset))
                || (Self::is_alignment_mask_operand(left)
                    && Self::is_size_plus_padding(right, assignments, size_locals, size_offset));
        }
        false
    }

    fn is_alignment_mask_operand(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|bits| Self::is_alignment_mask(bits))
    }

    fn is_size_plus_padding(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        let current = Self::unwrap(expression, assignments);
        if Self::is_size_operand(&current, assignments, size_locals, size_offset) {
            return true;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "+"
        {
            return (Self::is_size_operand(left, assignments, size_locals, size_offset)
                && matches!(SemanticConstants::try_int64(right), Some(7 | 15)))
                || (Self::is_size_operand(right, assignments, size_locals, size_offset)
                    && matches!(SemanticConstants::try_int64(left), Some(7 | 15)));
        }
        false
    }

    fn is_alignment_mask(mask: i64) -> bool {
        mask != 0 && (mask & 0xF) == 0
    }

    fn is_slot_address(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        aligned_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        // 不要顺着局部往下剥。valuetype 选择的一边就是「槽地址本身」，
        // 剥开以后会把 φ 局部误收成新开的栈槽，后面就认不出这次选择了。
        if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }

        let mut current = Self::unwrap(expression, assignments);
        for _depth in 0..8 {
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
            else {
                return false;
            };
            if operator.as_ref() != "-" {
                return false;
            }
            // Clone operands out so the loop can replace `current`.
            let left = left.clone();
            let right = right.clone();
            let right_owned: SemanticExpression = (*right).clone();
            drop(current);

            if Self::is_size_or_aligned(
                &right_owned,
                assignments,
                size_locals,
                aligned_locals,
                size_offset,
            ) {
                return true;
            }

            // `fp - (align(size) + 16)`
            if let SemanticExpressionKind::Binary {
                operator: add_op,
                left: add_left,
                right: add_right,
            } = &right_owned.kind
                && add_op.as_ref() == "+"
                && ((Self::is_size_or_aligned(
                    add_left.as_ref(),
                    assignments,
                    size_locals,
                    aligned_locals,
                    size_offset,
                ) && Self::is_frame_pad(add_right.as_ref()))
                    || (Self::is_size_or_aligned(
                        add_right.as_ref(),
                        assignments,
                        size_locals,
                        aligned_locals,
                        size_offset,
                    ) && Self::is_frame_pad(add_left.as_ref())))
            {
                return true;
            }

            // store_writeback 会连着扣 64 / 16：`(fp - 64) - 16 - align(size)`。
            if !Self::is_frame_pad(&right_owned) {
                return false;
            }

            current = Self::unwrap(&left, assignments);
        }

        false
    }

    fn is_frame_pad(expression: &SemanticExpression) -> bool {
        matches!(
            SemanticConstants::try_int64(expression),
            Some(8 | 16 | 32 | 64)
        )
    }

    fn is_size_or_aligned(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        aligned_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        Self::is_size_operand(expression, assignments, size_locals, size_offset)
            || Self::is_size_operand(expression, assignments, aligned_locals, size_offset)
            || Self::is_aligned_size(expression, assignments, size_locals, size_offset)
    }

    fn is_size_operand(
        expression: &SemanticExpression,
        assignments: &Assignments,
        size_locals: &HashSet<i32>,
        size_offset: i64,
    ) -> bool {
        let mut current: Arc<SemanticExpression> = Arc::new(expression.clone());
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let id = *id;
                if size_locals.contains(&id) {
                    return true;
                }

                if let Some(definition) = assignments.get(&id)
                    && matches!(definition.kind, SemanticExpressionKind::Local { .. })
                {
                    current = definition.clone();
                    continue;
                }
            }

            return Self::is_size_of(&current, assignments, size_offset);
        }
        false
    }

    fn try_slot(
        expression: &SemanticExpression,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
    ) -> Option<i32> {
        let mut current: Arc<SemanticExpression> = Arc::new(expression.clone());
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let id = *id;
                if slot_locals.contains(&id) {
                    return Some(id);
                }

                if let Some(definition) = assignments.get(&id)
                    && matches!(definition.kind, SemanticExpressionKind::Local { .. })
                {
                    current = definition.clone();
                    continue;
                }
            }

            return None;
        }
        None
    }

    fn try_slot_read(
        expression: &SemanticExpression,
        assignments: &Assignments,
        slot_locals: &HashSet<i32>,
    ) -> Option<i32> {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && matches!(arguments.len(), 1 | 2)
            && (arguments.len() == 1 || SemanticConstants::try_int64(&arguments[1]) == Some(0))
        {
            return Self::try_slot(&arguments[0], assignments, slot_locals);
        }
        None
    }

    fn try_memcpy(
        statement: &SemanticStatement,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let value: &SemanticExpression = match &statement.kind {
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
        if !matches!(name.as_ref(), "call.memcpy" | "memcpy") || arguments.len() < 3 {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            Arc::new(arguments[2].clone()),
        ))
    }

    fn try_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value: &Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            SemanticStatementKind::Return { value: Some(value) } => value,
            _ => return None,
        };
        if matches!(value.kind, SemanticExpressionKind::Call { .. }) {
            Some(value.clone())
        } else {
            None
        }
    }

    fn structure_return_local(call: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Call {
            structure_return: Some(slot),
            ..
        } = &call.kind
        else {
            return None;
        };
        match &slot.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn call_without_structure_return(call: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut cloned: SemanticExpression = (**call).clone();
        if let SemanticExpressionKind::Call {
            structure_return, ..
        } = &mut cloned.kind
        {
            *structure_return = None;
        }
        Arc::new(cloned)
    }

    fn is_open_shared_method(method: &SemanticMethod) -> bool {
        FullySharedGenericAbi::is_fully_shared_generic_method(&method.method)
            || method.method.generic_arity > 0
            || Self::is_generic_declaring_type(&method.method.declaring_type)
    }

    /// 实例方法挂在泛型类型上时，codegen 同样走 `method->klass->rgctx_data`
    /// 和 `il2cpp_codegen_sizeof`。方法自己的 GenericArity 经常是 0。
    fn is_generic_declaring_type(ty: &TypeKey) -> bool {
        ty.is_constructed()
            || FullySharedGenericAbi::is_fully_shared_generic_type(ty)
            || ty.name.contains('`')
            || (ty.name.contains('<') && ty.name.ends_with('>'))
    }

    fn is_open_generic_return(call: &SemanticExpression) -> bool {
        if Self::is_item_getter(call) && Self::is_generic_call_site(call) {
            return true;
        }

        if let SemanticExpressionKind::Call {
            method: Some(key), ..
        } = &call.kind
            && FullySharedGenericAbi::is_fully_shared_generic_method(key)
        {
            return true;
        }

        match &call.ty {
            TypeConstraint::ManagedReference {
                ty: Some(type_key), ..
            } => {
                SharedGenericUseFolding::is_type_parameter(type_key)
                    || FullySharedGenericAbi::is_fully_shared_generic_type(type_key)
            }
            TypeConstraint::ManagedValue { ty: type_key, .. } => {
                SharedGenericUseFolding::is_type_parameter(type_key)
                    || FullySharedGenericAbi::is_fully_shared_generic_type(type_key)
            }
            _ => false,
        }
    }

    fn is_generic_call_site(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            structure_return,
            ..
        } = &call.kind
        else {
            return false;
        };
        if structure_return.is_some() {
            return true;
        }
        if let Some(method_key) = method
            && Self::is_generic_declaring_type(&method_key.declaring_type)
        {
            return true;
        }
        if let Some(receiver) = receiver {
            match &receiver.ty {
                TypeConstraint::ManagedReference { ty: Some(rec), .. } => {
                    return Self::is_generic_declaring_type(rec);
                }
                TypeConstraint::ManagedValue { ty: val_rec, .. } => {
                    return Self::is_generic_declaring_type(val_rec);
                }
                _ => {}
            }
        }
        false
    }

    fn is_item_getter(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        if let Some(method_key) = method
            && matches!(method_key.name.as_ref(), "get_Item" | "Item")
        {
            return true;
        }

        let display = display_name.as_ref();
        display == "get_Item"
            || display == "Item"
            || display.ends_with(".get_Item")
            || display.ends_with(".Item")
    }

    fn is_type_info(expression: &SemanticExpression, assignments: &Assignments) -> bool {
        let mut current = Self::unwrap(expression, assignments);
        if Self::is_named_type_usage(&current) || Self::is_method_info(&current) {
            return true;
        }

        // sizeof / alloca 的 klass 经常是
        // method->klass->rgctx_data 的 ldp 高半，还没收成 typeof。
        for _depth in 0..10 {
            let is_load = matches!(
                &current.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")
                        && !arguments.is_empty()
            );
            if !is_load {
                return Self::is_named_type_usage(&current) || Self::is_method_info(&current);
            }

            let next_base = match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments[0].clone(),
                _ => return Self::is_named_type_usage(&current) || Self::is_method_info(&current),
            };
            current = Self::unwrap(&next_base, assignments);
            if Self::is_named_type_usage(&current) || Self::is_method_info(&current) {
                return true;
            }
        }

        false
    }

    fn is_named_type_usage(expression: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind {
            let name = name.as_ref();
            return name.starts_with("metadata.type:")
                || name.starts_with("typeof:")
                || try_parse_type_usage_name(name).is_some();
        }
        false
    }

    fn is_method_info(expression: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind {
            let name = name.as_ref();
            return name.starts_with("runtime.methodinfo") || name.starts_with("metadata.method:");
        }
        false
    }

    fn unwrap(
        expression: &SemanticExpression,
        assignments: &Assignments,
    ) -> Arc<SemanticExpression> {
        let mut current: Arc<SemanticExpression> = Arc::new(expression.clone());
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            return current;
        }
        current
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max: i32 = -1;
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                max = max.max(*id);
            }
        }
        max + 1
    }
}
