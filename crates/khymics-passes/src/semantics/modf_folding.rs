//! Port of `Khymics.Decompiler/Semantics/ModfFolding.cs`.
//!
//! 把 C `modf`/`modff` 收成源码形状。libm 约定是 `frac = modf(x, &iptr)`：
//! 向零截断写进 `*iptr`，返回小数部分。`*iptr` 落在丢失的 `sp-N` 槽、
//! 结果又没人用时整句删掉；结果有人用时改成 `x - Truncate(x)`。
//! 目的槽被后文读时，那些读按支配关系接到最近一次写的那次 modf 的整数部分。
//!
//! FLOAT ORDER: `Fractional`/`Integral` 只组装 `x - Truncate(x)` / `Truncate(x)`
//! 调用，不做任何浮点运算；操作数顺序与 C# 一致。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IConstantMemoryReader;

pub struct ModfFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 槽局部当 `*iptr` 时的整数部分键：编号配一个不可能是帧位移的偏移，和按地址算的键分开。
const SLOT_KEY_OFFSET: i64 = i64::MIN;

/// 定义表外加一份「只经 modf 写的帧槽」，随定义表一起传给各处判据。
struct SlotDefinitions {
    inner: IndexMap<i32, Arc<SemanticExpression>>,
    slots: HashSet<i32>,
}

impl SlotDefinitions {
    fn get(&self, id: i32) -> Option<&Arc<SemanticExpression>> {
        self.inner.get(&id)
    }
}

pub struct ModfFolding;

fn math_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Math")
}

fn mathf_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "MathF")
}

impl ModfFolding {
    pub fn apply(method: SemanticMethod) -> ModfFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::UNKNOWN_CALL | super::pass_relevance::MATH_VECTOR) {
            return ModfFoldingResult {
                method,
                folded: 0,
            };
        }
        Self::apply_inner(method, None)
    }

    /// C# 只取 `IConstantMemoryReader?` 的 `IsReadOnly`/`TryRead`（经 `Image` 的镜像读，见 C# `Image`）。
    /// NOTE(port): 镜像读在 Rust 里经 `IConstantMemoryReader`，`apply` 入口不带 reader 时 `Image` 只认立即数像。
    pub fn apply_with_memory(
        method: SemanticMethod,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> ModfFoldingResult {
        let _ = memory;
        Self::apply_inner(method, memory)
    }

    fn apply_inner(
        method: SemanticMethod,
        _memory: Option<&dyn IConstantMemoryReader>,
    ) -> ModfFoldingResult {
        let mut definitions = SlotDefinitions {
            inner: SemanticDefinitions::collect(&method),
            slots: HashSet::new(),
        };
        let only_slots = Self::modf_only_slots(&method, &definitions);
        definitions.slots.extend(only_slots);

        let integrals = Self::collect_integrals(&method, &definitions);
        let fractionals = Self::collect_fractionals(&method, &definitions);

        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (position, statement) in block.statements.iter().enumerate() {
                let mut current = statement.clone();

                if let Some(slots) = integrals.get(&(block.id, position as i32)) {
                    let replaced = Self::replace_integral_reads_statement(
                        &current,
                        &definitions,
                        slots,
                        &folded,
                    );
                    if replaced != current {
                        current = replaced;
                        changed = true;
                    }
                }

                if !fractionals.is_empty() {
                    let replaced =
                        Self::replace_local_reads_statement(&current, &fractionals, &folded);
                    if replaced != current {
                        current = replaced;
                        changed = true;
                    }
                }

                if let SemanticStatementKind::Expression { value } = &current.kind
                    && let Some((unused_dest, unused_value)) = Self::try_split(value, &definitions)
                {
                    if Self::is_unused_temp_destination(&unused_dest, &definitions) {
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }

                    // 帧槽局部被复写过（不在 ModfOnlySlots 里）：modf 仍会向该浮点槽写入整数部分 `Truncate(x)`。
                    if let SemanticExpressionKind::Local { .. } = &unused_dest.kind
                        && matches!(&unused_dest.ty, TypeConstraint::Float { .. })
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: unused_dest.clone(),
                                value: Self::integral(&unused_value),
                            },
                            evidence: current.evidence.clone(),
                        });
                        folded.set(folded.get() + 1);
                        changed = true;
                        continue;
                    }

                    statements.push(current);
                    continue;
                }

                // 赋给结果的 modf 调用若写向已复用的浮点帧槽局部（非 ModfOnlySlots），在把调用折为 `x - Truncate(x)` 之前，
                // 必须同步发射 `slot = Truncate(x)`，否则后续对 `slot` 的读会接到复写前的过期值。
                if let Some(call) = Self::modf_statement_call(&current)
                    && let Some((modf_dest, modf_value)) = Self::try_split(&call, &definitions)
                    && matches!(&modf_dest.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&modf_dest.ty, TypeConstraint::Float { .. })
                    && !matches!(&modf_dest.kind, SemanticExpressionKind::Local { id, .. } if definitions.slots.contains(id))
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: modf_dest.clone(),
                            value: Self::integral(&modf_value),
                        },
                        evidence: current.evidence.clone(),
                    });
                    changed = true;
                }

                let next = Self::rewrite_statement(&current, &definitions, &folded);
                if next != current {
                    changed = true;
                }
                statements.push(next);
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

        if folded.get() == 0 {
            ModfFoldingResult { method, folded: 0 }
        } else {
            ModfFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &SlotDefinitions,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next = Self::rewrite(value, definitions, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: next,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next = Self::rewrite(value, definitions, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next = Self::rewrite(value, definitions, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(next) },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::rewrite(condition, definitions, folded);
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some((_, value)) = Self::try_split(expression, definitions) {
            folded.set(folded.get() + 1);
            return Self::fractional(&value);
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite(left, definitions, folded);
                let new_right = Self::rewrite(right, definitions, folded);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::rewrite(operand, definitions, folded);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::rewrite(value, definitions, folded));
                let new_arguments = Self::rewrite_all(arguments, definitions, folded);
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_same && new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: new_receiver,
                            arguments: new_arguments,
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
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_arguments = Self::rewrite_all(arguments, definitions, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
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
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::rewrite_all(arguments, definitions, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    fn rewrite_all(
        arguments: &Arc<[SemanticExpression]>,
        definitions: &SlotDefinitions,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let next = Self::rewrite(&Arc::new(argument.clone()), definitions, folded);
            if *next != *argument {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    /// 返回 `(destination, value)`；destination 是实参本身（按下标认出，避免 Arc 副本指针不等）。
    fn try_split(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_modf_name(name) {
            return None;
        }

        let mut destination_index: Option<usize> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let peeled = SemanticDefinitions::deref(&argument_arc, &definitions.inner);
            if Self::is_hidden_method_info(&peeled) || destination_index.is_some() {
                continue;
            }
            if Self::looks_like_pointer(&peeled, definitions) {
                destination_index = Some(index);
            }
        }

        if destination_index.is_none()
            && let Some(slot_index) = Self::slot_destination_index(expression, definitions)
        {
            destination_index = Some(slot_index);
        }
        let destination_index = destination_index?;

        let mut untyped: Option<Arc<SemanticExpression>> = None;
        let mut value: Option<Arc<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if index == destination_index {
                continue;
            }
            let argument_arc = Arc::new(argument.clone());
            let peeled = SemanticDefinitions::deref(&argument_arc, &definitions.inner);
            if Self::is_hidden_method_info(&peeled) {
                continue;
            }
            if matches!(&argument.ty, TypeConstraint::Float { .. })
                || matches!(&peeled.ty, TypeConstraint::Float { .. })
            {
                value = Some(argument_arc);
                break;
            }
            if untyped.is_none()
                && !matches!(&argument.ty, TypeConstraint::Integer { .. })
                && !matches!(&peeled.ty, TypeConstraint::Integer { .. })
            {
                untyped = Some(argument_arc);
            }
        }

        let value = value.or(untyped)?;
        Some((Arc::new(arguments[destination_index].clone()), value))
    }

    fn is_modf_name(name: &str) -> bool {
        let leaf = name.strip_prefix("call.").unwrap_or(name);
        matches!(leaf, "modf" | "modff")
    }

    /// 实参里第一颗不是隐藏 MethodInfo 的浮点局部，且它是只经 modf 写的帧槽（见 `modf_only_slots`）。
    /// 后面还得有别的实参当 x，否则不认。返回它在实参表里的下标。
    fn slot_destination_index(
        intrinsic: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
    ) -> Option<usize> {
        let index = Self::iptr_argument_index(intrinsic, definitions)?;
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind else {
            return None;
        };
        definitions.slots.contains(id).then_some(index)
    }

    /// 整数寄存器那一位（AAPCS64 里排在最前、跳过隐藏 MethodInfo）上的浮点局部；后面还得有别的实参当 x。
    fn iptr_argument_index(
        intrinsic: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
    ) -> Option<usize> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
            return None;
        };
        let visible: Vec<usize> = arguments
            .iter()
            .enumerate()
            .filter(|(_, argument)| {
                let peeled =
                    SemanticDefinitions::deref(&Arc::new((*argument).clone()), &definitions.inner);
                !Self::is_hidden_method_info(&peeled)
            })
            .map(|(index, _)| index)
            .collect();
        if visible.len() < 2 {
            return None;
        }
        let first = &arguments[visible[0]];
        if matches!(&first.kind, SemanticExpressionKind::Local { .. })
            && matches!(&first.ty, TypeConstraint::Float { .. })
        {
            Some(visible[0])
        } else {
            None
        }
    }

    /// 只经 modf 写的帧槽局部：从没被整颗赋值，全方法的每一次出现要么是某次 modf 的 `*iptr` 实参，要么是普通的读。
    fn modf_only_slots(method: &SemanticMethod, definitions: &SlotDefinitions) -> HashSet<i32> {
        let mut candidates: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                        && Self::is_modf_name(name)
                        && let Some(index) = Self::iptr_argument_index(&expression, definitions)
                    {
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &expression.kind
                        else {
                            unreachable!()
                        };
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                            && !definitions.inner.contains_key(id)
                        {
                            candidates.insert(*id);
                        }
                    }
                }
            }
        }

        if candidates.is_empty() {
            return candidates;
        }

        let mut rejected: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        Self::reject_written(target, &candidates, &mut rejected);
                        Self::scan_slot_uses(value, &candidates, &mut rejected, definitions);
                        Self::scan_slot_uses(target, &candidates, &mut rejected, definitions);
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        for local in arguments.iter().flat_map(|argument| {
                            SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                        }) {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind
                                && candidates.contains(id)
                            {
                                rejected.insert(*id);
                            }
                        }
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            Self::scan_slot_uses(&root, &candidates, &mut rejected, definitions);
                        }
                    }
                }
            }
        }

        candidates.retain(|id| !rejected.contains(id));
        candidates
    }

    fn reject_written(
        target: &Arc<SemanticExpression>,
        candidates: &HashSet<i32>,
        rejected: &mut HashSet<i32>,
    ) {
        let mut current = target.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = receiver.clone();
        }
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && candidates.contains(id)
        {
            rejected.insert(*id);
        }
    }

    /// 出现在别的运行时内建 / 调用实参里（modf 的 iptr 位除外）的候选槽都不算只经 modf 写。
    fn scan_slot_uses(
        expression: &Arc<SemanticExpression>,
        candidates: &HashSet<i32>,
        rejected: &mut HashSet<i32>,
        definitions: &SlotDefinitions,
    ) {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                let iptr_index = if Self::is_modf_name(name) {
                    Self::iptr_argument_index(expression, definitions)
                } else {
                    None
                };
                for (index, argument) in arguments.iter().enumerate() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && candidates.contains(id)
                        && Some(index) != iptr_index
                    {
                        rejected.insert(*id);
                    }
                    Self::scan_slot_uses(
                        &Arc::new(argument.clone()),
                        candidates,
                        rejected,
                        definitions,
                    );
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::scan_slot_uses(receiver, candidates, rejected, definitions);
                }
                for (index, argument) in arguments.iter().enumerate() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && candidates.contains(id)
                        && !parameter_types.is_empty()
                        && index < parameter_types.len()
                        && matches!(&parameter_types[index], TypeConstraint::ManagedByRef { .. })
                    {
                        rejected.insert(*id);
                    }
                    Self::scan_slot_uses(
                        &Arc::new(argument.clone()),
                        candidates,
                        rejected,
                        definitions,
                    );
                }
            }
            _ => {
                for child in SemanticExpressionWalk::children(expression) {
                    Self::scan_slot_uses(&child, candidates, rejected, definitions);
                }
            }
        }
    }

    fn is_hidden_method_info(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("runtime.methodinfo") || name.starts_with("metadata.method"))
    }

    fn looks_like_pointer(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "-" | "add" | "sub")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "ptr.add"
                    | "ptr.subtract"
                    | "arm64.add"
                    | "arm64.sub"
                    | "arm64.store_writeback"
                    | "Default"
                    | "Uninitialized"
            ),
            SemanticExpressionKind::Local { .. } => {
                matches!(&expression.ty, TypeConstraint::Integer { .. })
                    || (if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        definitions
                            .get(*id)
                            .is_some_and(|defined| Self::is_compiler_temp_definition(defined))
                    } else {
                        false
                    })
            }
            SemanticExpressionKind::Parameter { .. } => {
                matches!(&expression.ty, TypeConstraint::Integer { .. })
            }
            _ => FramePointerAddressFolding::is_lost_stack_allocation(expression),
        }
    }

    /// Mathf.RoundToInt / 同类助手会 `modf(x, &tmp)` 再自己 `Round`。
    /// tmp 是丢失的 sp 槽、裸 Default，或 `t = default` 的编译器局部，源码里没有。
    fn is_unused_temp_destination(
        destination: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
    ) -> bool {
        let peeled = SemanticDefinitions::deref(destination, &definitions.inner);
        (matches!(&destination.kind, SemanticExpressionKind::Local { id, .. } if definitions.slots.contains(id)))
            || FramePointerAddressFolding::try_offset_from_lost_frame(
                destination,
                Some(&definitions.inner),
            )
            .is_some()
            || FramePointerAddressFolding::is_lost_stack_allocation(&peeled)
            || Self::is_compiler_temp_definition(&peeled)
            || (matches!(&destination.kind, SemanticExpressionKind::Local { id, .. }
                if definitions.get(*id).is_some_and(|defined| Self::is_compiler_temp_definition(defined))))
    }

    fn is_compiler_temp_definition(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    /// `modf` 的返回值（小数部分）在那颗"调用破坏了 caller-saved 寄存器 v0"上。
    fn collect_fractionals(
        method: &SemanticMethod,
        definitions: &SlotDefinitions,
    ) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut fractionals: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for index in 0..block.statements.len() {
                let SemanticStatementKind::Expression { value: call } =
                    &block.statements[index].kind
                else {
                    continue;
                };
                let Some((destination, value)) = Self::try_split(call, definitions) else {
                    continue;
                };
                if !Self::is_unused_temp_destination(&destination, definitions) {
                    continue;
                }
                for probe in index + 1..block.statements.len() {
                    let statement = &block.statements[probe];
                    if let SemanticStatementKind::Assign {
                        target,
                        value: assigned,
                    } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let SemanticExpressionKind::Unknown { reason, .. } = &assigned.kind
                        && reason.starts_with("调用破坏了 caller-saved")
                    {
                        fractionals.insert(*id, value.clone());
                        break;
                    }
                    if !matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                        if matches!(&value.kind, SemanticExpressionKind::Unknown { .. }))
                    {
                        break;
                    }
                }
            }
        }
        fractionals
    }

    /// 把读那颗 clobber 的地方换成 `x - Truncate(x)`（没改就返回原对象）。
    fn replace_local_reads_statement(
        statement: &SemanticStatement,
        fractionals: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next = Self::replace_local_reads(value, fractionals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: next,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next = Self::replace_local_reads(value, fractionals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next = Self::replace_local_reads(value, fractionals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(next) },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let next = Self::replace_local_reads(value, fractionals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::replace_local_reads(condition, fractionals, folded);
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let next = Self::replace_all_local_reads(arguments, fractionals, folded);
                if next == *arguments {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: next,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn replace_all_local_reads(
        arguments: &Arc<[SemanticExpression]>,
        fractionals: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let next = Self::replace_local_reads(&Arc::new(argument.clone()), fractionals, folded);
            if *next != *argument {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn replace_local_reads(
        expression: &Arc<SemanticExpression>,
        fractionals: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(value) = fractionals.get(id)
        {
            folded.set(folded.get() + 1);
            return Self::fractional(value);
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::replace_local_reads(left, fractionals, folded);
                let new_right = Self::replace_local_reads(right, fractionals, folded);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::replace_local_reads(operand, fractionals, folded);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::replace_local_reads(value, fractionals, folded));
                let new_arguments = Self::replace_all_local_reads(arguments, fractionals, folded);
                if receiver.is_none() {
                    if new_arguments == *arguments {
                        return expression.clone();
                    }
                } else {
                    let receiver_same = match (&new_receiver, receiver) {
                        (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                        _ => false,
                    };
                    if receiver_same && new_arguments == *arguments {
                        return expression.clone();
                    }
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
                        arguments: new_arguments,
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
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let new_receiver = Self::replace_local_reads(receiver, fractionals, folded);
                if Arc::ptr_eq(&new_receiver, receiver) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(new_receiver),
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field { .. } => expression.clone(),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::replace_all_local_reads(arguments, fractionals, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_arguments = Self::replace_all_local_reads(arguments, fractionals, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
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
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::replace_local_reads(array, fractionals, folded);
                let new_index = Self::replace_local_reads(index, fractionals, folded);
                let new_second = second
                    .as_ref()
                    .map(|value| Self::replace_local_reads(value, fractionals, folded));
                let second_same = match (&new_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&new_array, array) && Arc::ptr_eq(&new_index, index) && second_same {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    /// 目的指针被后文读的 modf：算出**每一处读**该接到哪个整数部分（按支配关系挑最近的那次写）。
    fn collect_integrals(
        method: &SemanticMethod,
        definitions: &SlotDefinitions,
    ) -> HashMap<(i32, i32), HashMap<(i32, i64), Arc<SemanticExpression>>> {
        let mut writers: Vec<((i32, i64), i32, i32, Arc<SemanticExpression>)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(call) = Self::modf_statement_call(statement) else {
                    continue;
                };
                let Some((destination, value)) = Self::try_split(&call, definitions) else {
                    continue;
                };
                if !Self::is_unused_temp_destination(&destination, definitions) {
                    continue;
                }
                let destination_local_id = match &destination.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                };
                if destination_local_id.is_some_and(|id| definitions.slots.contains(&id)) {
                    writers.push((
                        (
                            destination_local_id.expect("checked above"),
                            SLOT_KEY_OFFSET,
                        ),
                        block.id,
                        index as i32,
                        value,
                    ));
                } else if let Some((basis, offset)) =
                    Self::try_address(&destination, definitions, 0)
                {
                    writers.push(((basis, offset), block.id, index as i32, value));
                }
            }
        }

        if writers.is_empty() {
            return HashMap::new();
        }

        let dominators = SemanticDominators::compute(method);
        let slot_keys: HashSet<i32> = writers
            .iter()
            .filter(|writer| writer.0.1 == SLOT_KEY_OFFSET)
            .map(|writer| writer.0.0)
            .collect();
        let mut per_statement: HashMap<(i32, i32), HashMap<(i32, i64), Arc<SemanticExpression>>> =
            HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                // 这一句自己就是写那颗槽的 modf 时，实参位上的槽局部是地址，不是读。
                let written: Option<i32> = Self::modf_statement_call(statement)
                    .and_then(|writer| Self::try_split(&writer, definitions))
                    .and_then(|(slot, _)| match &slot.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    });
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let key: (i32, i64);
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && slot_keys.contains(id)
                        && Some(*id) != written
                    {
                        key = (*id, SLOT_KEY_OFFSET);
                    } else if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                        && let Some((basis, offset)) =
                            Self::try_address(&expression, definitions, 0)
                    {
                        key = (basis, offset);
                    } else {
                        continue;
                    }

                    let slots = per_statement.entry((block.id, index as i32)).or_default();
                    if !slots.contains_key(&key)
                        && let Some(integral) = Self::dominating_integral(
                            &writers,
                            &dominators,
                            key,
                            block.id,
                            index as i32,
                        )
                    {
                        slots.insert(key, integral);
                    }
                }
            }
        }
        per_statement
    }

    /// 语句里那次 modf：表达式语句 `modf(&ip, x)`，或 `r = modf(&ip, x)`。
    fn modf_statement_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign {
                target,
                value: call,
            } if matches!(&target.kind, SemanticExpressionKind::Local { .. }) => Some(call.clone()),
            _ => None,
        }
    }

    fn dominating_integral(
        writers: &[((i32, i64), i32, i32, Arc<SemanticExpression>)],
        dominators: &SemanticDominators,
        key: (i32, i64),
        block: i32,
        index: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let mut same_block: Option<Arc<SemanticExpression>> = None;
        let mut nearest: Option<&((i32, i64), i32, i32, Arc<SemanticExpression>)> = None;
        for writer in writers {
            if writer.0 != key {
                continue;
            }
            if writer.1 == block {
                if writer.2 < index {
                    same_block = Some(writer.3.clone());
                }
                continue;
            }
            if !dominators.dominates(writer.1, block) {
                continue;
            }
            // 支配者之间全序：被现有最近的支配 = 更深 = 更近。
            if nearest.is_none_or(|current| dominators.dominates(current.1, writer.1)) {
                nearest = Some(writer);
            }
        }
        same_block.or_else(|| nearest.map(|writer| writer.3.clone()))
    }

    fn replace_integral_reads_statement(
        statement: &SemanticStatement,
        definitions: &SlotDefinitions,
        integrals: &HashMap<(i32, i64), Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next = Self::replace_integral_reads(value, definitions, integrals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: next,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next = Self::replace_integral_reads(value, definitions, integrals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next = Self::replace_integral_reads(value, definitions, integrals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(next) },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let next = Self::replace_integral_reads(value, definitions, integrals, folded);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::replace_integral_reads(condition, definitions, integrals, folded);
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let next =
                    Self::replace_all_integral_reads(arguments, definitions, integrals, folded);
                if next == *arguments {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: next,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn replace_all_integral_reads(
        arguments: &Arc<[SemanticExpression]>,
        definitions: &SlotDefinitions,
        integrals: &HashMap<(i32, i64), Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let next = Self::replace_integral_reads(
                &Arc::new(argument.clone()),
                definitions,
                integrals,
                folded,
            );
            if *next != *argument {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn replace_integral_reads(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
        integrals: &HashMap<(i32, i64), Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
            && let Some((basis, offset)) = Self::try_address(expression, definitions, 0)
            && let Some(value) = integrals.get(&(basis, offset))
        {
            // 读的宽度可能比算出来的宽（落层按寄存器宽度记），整数部分本身是拿值算的。
            folded.set(folded.get() + 1);
            return Self::integral(value);
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(slot_value) = integrals.get(&(*id, SLOT_KEY_OFFSET))
        {
            folded.set(folded.get() + 1);
            return Self::integral(slot_value);
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::replace_integral_reads(left, definitions, integrals, folded);
                let new_right = Self::replace_integral_reads(right, definitions, integrals, folded);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand =
                    Self::replace_integral_reads(operand, definitions, integrals, folded);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_receiver = receiver.as_ref().map(|value| {
                    Self::replace_integral_reads(value, definitions, integrals, folded)
                });
                let new_arguments =
                    Self::replace_all_integral_reads(arguments, definitions, integrals, folded);
                if receiver.is_none() {
                    if new_arguments == *arguments {
                        return expression.clone();
                    }
                } else {
                    let receiver_same = match (&new_receiver, receiver) {
                        (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                        _ => false,
                    };
                    if receiver_same && new_arguments == *arguments {
                        return expression.clone();
                    }
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
                        arguments: new_arguments,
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
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let new_receiver =
                    Self::replace_integral_reads(receiver, definitions, integrals, folded);
                if Arc::ptr_eq(&new_receiver, receiver) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(new_receiver),
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field { .. } => expression.clone(),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments =
                    Self::replace_all_integral_reads(arguments, definitions, integrals, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let new_arguments =
                    Self::replace_all_integral_reads(arguments, definitions, integrals, folded);
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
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
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::replace_integral_reads(array, definitions, integrals, folded);
                let new_index = Self::replace_integral_reads(index, definitions, integrals, folded);
                let new_second = second.as_ref().map(|value| {
                    Self::replace_integral_reads(value, definitions, integrals, folded)
                });
                let second_same = match (&new_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&new_array, array) && Arc::ptr_eq(&new_index, index) && second_same {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    /// 地址归一到 `(基址局部编号, 字节位移)`。
    fn try_address(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
        depth: i32,
    ) -> Option<(i32, i64)> {
        if depth > 6 {
            return None;
        }
        if let Some(address) = Self::try_address_shape(expression, definitions, depth) {
            return Some(address);
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            return Some((*id, 0));
        }
        None
    }

    fn try_address_shape(
        expression: &Arc<SemanticExpression>,
        definitions: &SlotDefinitions,
        depth: i32,
    ) -> Option<(i32, i64)> {
        let current = SemanticDefinitions::deref(expression, &definitions.inner);
        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => Some((*id, 0)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some((basis, right_offset)) =
                    Self::try_address(right, definitions, depth + 1)
                    && let Some(left_const) = SemanticConstants::try_int64(left)
                {
                    return Some((basis, right_offset + left_const));
                }
                if let Some((basis, left_base)) = Self::try_address(left, definitions, depth + 1)
                    && let Some(right_const) = SemanticConstants::try_int64(right)
                {
                    return Some((basis, left_base + right_const));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() >= 2 =>
            {
                let (basis, load_base) =
                    Self::try_address(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                let load_extra = SemanticConstants::try_int64(&arguments[1])?;
                Some((basis, load_base + load_extra))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound_part" | "arm64.ext")
                && arguments.len() == 2 =>
            {
                let lane = SemanticConstants::try_int64(&arguments[1])?;
                let (basis, part_base) =
                    Self::try_address(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                (lane % 4 == 0).then_some((basis, part_base + lane))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let delta = SemanticConstants::try_int64(&arguments[1])?;
                let (basis, added_base) =
                    Self::try_address(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                Some((basis, added_base + delta))
            }
            _ => None,
        }
    }

    fn truncate_call(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let owner = if matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) {
            mathf_type()
        } else {
            math_type()
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, "Truncate")),
                display_name: Arc::from("Truncate"),
                receiver: None,
                arguments: Arc::from(vec![(**value).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::new()),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: value.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    fn integral(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Self::truncate_call(value)
    }

    fn fractional(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let truncate = Self::truncate_call(value);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("-"),
                left: value.clone(),
                right: truncate,
            },
            ty: value.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }
}
