//! Port of `Khymics.Decompiler/Semantics/ValueTypeCopyFolding.cs`.
//!
//! 把值类型上的 `memcpy` 收成普通赋值：数组元素、整颗值（sret 返回）、
//! `memset(dest, 0, sizeof(T))` 清零。体积来自 `IInstanceFieldLookup.UnboxedInstanceSize`。
//! 栈槽因此也能定成元素类型：后面的 `store.unknown(v, sp, off)` 才能按装箱/未装箱字段表收成 `local.field = v`。
//!
//! `ArrayAddressing.TrySlot` / `CollectByteCursors` / `AddUniformAddresses`（F2）已落地导出，
//! 本文件 `try_slot` 现直接转发 `ArrayAddressing::try_slot`（initial_offset=0），
//! `apply` 用真实的 `collect_byte_cursors` 与 `add_uniform_addresses`。本地
//! `ArrayByteCursor` 占位已删除，改用 F2 的 `array_addressing::ArrayByteCursor`。
//! `MethodInfoCallFolding.WithoutCompilerHiddenMethodInfo`（F3）当前
//! 在其文件为 deferred 恒等，本文件调用其真实入口。

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::array_addressing::{ArrayAddressing, ArrayByteCursor};
use super::frame_addresses::FrameAddresses;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IMethodReturnTypeLookup};

#[derive(Clone, Debug)]
pub struct ValueTypeCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ValueTypeCopyFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

type Cursors = HashMap<i32, ArrayByteCursor>;

const OBJECT_HEADER: i64 = 16;

pub struct ValueTypeCopyFolding;

struct CopySite {
    array: Arc<SemanticExpression>,
    index: Arc<SemanticExpression>,
    slot: Arc<SemanticExpression>,
    element_type: TypeConstraint,
    slot_id: i32,
    destination: Option<Arc<SemanticExpression>>,
}

struct ElementSite {
    array: Arc<SemanticExpression>,
}

impl ValueTypeCopyFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueTypeCopyFoldingResult {
        let Some(lookup) = lookup else {
            return ValueTypeCopyFoldingResult::new(method, 0);
        };

        let mut total_folded = 0i32;
        let mut current = method;
        for _round in 0..3 {
            let mut definitions = SemanticDefinitions::collect(&current);
            // F2 `ArrayAddressing.AddUniformAddresses` 已导出（见文件头）。
            ArrayAddressing::add_uniform_addresses(&current, &mut definitions);
            let cursors: Cursors = ArrayAddressing::collect_byte_cursors(&current);
            let uses = Self::local_uses(&current);
            let step = Self::apply_step(&current, lookup, &definitions, &cursors, &uses);
            if step.folded == 0 {
                break;
            }
            current = step.method;
            total_folded += step.folded;
        }

        ValueTypeCopyFoldingResult::new(current, total_folded)
    }

    // 本地 `add_uniform_assignments` 已删除：改用 F2 `ArrayAddressing::add_uniform_addresses`
    // （见 `apply`）。原本地版只做「多次赋值且全同」收拢，F2 版按均匀地址算式收拢，覆盖更全。

    fn local_uses(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut uses: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let target_id = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            Some((*id, Arc::as_ptr(target) as usize))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        // 赋值目标本身不算读（C# 按节点引用排除；此处按指针近似）。
                        if target_id.is_some_and(|(tid, tptr)| {
                            tid == *id && tptr == Arc::as_ptr(&node) as usize
                        }) {
                            continue;
                        }
                        *uses.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        uses
    }

    fn apply_step(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        definitions: &Definitions,
        cursors: &Cursors,
        uses: &HashMap<i32, i32>,
    ) -> ValueTypeCopyFoldingResult {
        let context = method.method.declaring_type.clone();
        let copies = Self::find_copies(method, definitions, lookup, &context, cursors);
        let elements = Self::find_element_assignments(method);

        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if let Some(sret_body) =
                Self::try_rewrite_incoming_sret_return(block, &method.return_type, definitions)
                    .or_else(|| {
                        Self::try_rewrite_sret_of_whole_value(
                            block,
                            &method.return_type,
                            definitions,
                        )
                    })
                    .or_else(|| {
                        Self::try_rewrite_sret_call_copy(
                            block,
                            &method.return_type,
                            definitions,
                            lookup,
                            &context,
                        )
                    })
            {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(sret_body),
                        block.exception_successors.clone(),
                    ),
                );
                folded.set(folded.get() + 1);
                continue;
            }

            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            // 同块内到达定义：前一条 memcpy 刚把 `x = src` 折成赋值时，后一条能立即顺着刚写下的值解析嵌套字段。
            let mut local_definitions: Definitions = definitions.clone();
            // 同块内写往原始栈槽的整颗结构体拷贝表。
            let mut copied_frame_slots: HashMap<
                (i32, i64),
                (Arc<SemanticExpression>, TypeKey, i64),
            > = HashMap::new();

            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    copied_frame_slots.clear();
                }

                if let Some(defined) = Self::try_rewrite_definition(statement, &copies) {
                    Self::track_assign(&defined, &mut local_definitions, &mut copied_frame_slots);
                    statements.push(defined);
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if Self::is_zeroing_store(statement, &copies, &local_definitions) {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if let Some(assigned) =
                    Self::try_rewrite_memcpy(statement, &copies, &local_definitions)
                {
                    Self::track_assign(&assigned, &mut local_definitions, &mut copied_frame_slots);
                    statements.push(assigned);
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if let Some(returned_copy) = Self::try_rewrite_return_memcpy(
                    statement,
                    &method.return_type,
                    &local_definitions,
                    lookup,
                    &context,
                )
                .or_else(|| {
                    Self::try_rewrite_whole_struct_statement(
                        statement,
                        &local_definitions,
                        lookup,
                        &context,
                        cursors,
                        uses,
                    )
                })
                .or_else(|| {
                    Self::try_rewrite_from_copied_frame_slot(
                        statement,
                        &copied_frame_slots,
                        &local_definitions,
                        lookup,
                        &context,
                    )
                }) {
                    Self::track_assign(
                        &returned_copy,
                        &mut local_definitions,
                        &mut copied_frame_slots,
                    );
                    statements.push(returned_copy);
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if Self::try_record_copied_frame_slot(
                    statement,
                    &mut copied_frame_slots,
                    &local_definitions,
                    lookup,
                    &context,
                    cursors,
                    uses,
                ) {
                    statements.push(statement.clone());
                    continue;
                }

                if let Some(cleared) =
                    Self::try_rewrite_memset(statement, &local_definitions, lookup, &context)
                {
                    Self::track_assign(&cleared, &mut local_definitions, &mut copied_frame_slots);
                    statements.push(cleared);
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if Self::is_copy_write_barrier(statement, &copies, &local_definitions)
                    || Self::is_element_write_barrier(
                        statement,
                        &elements,
                        &local_definitions,
                        lookup,
                        &context,
                        cursors,
                    )
                {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                let count = Cell::new(folded.get());
                let rewritten_value = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression| {
                        Self::fold_whole_struct_value(
                            expression,
                            &local_definitions,
                            lookup,
                            &context,
                            &count,
                        )
                    },
                    false,
                );
                folded.set(count.get());
                if rewritten_value != *statement {
                    Self::track_assign(
                        &rewritten_value,
                        &mut local_definitions,
                        &mut copied_frame_slots,
                    );
                    statements.push(rewritten_value);
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
                Self::track_assign(statement, &mut local_definitions, &mut copied_frame_slots);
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

        if folded.get() == 0 {
            ValueTypeCopyFoldingResult::new(method.clone(), 0)
        } else {
            ValueTypeCopyFoldingResult::new(
                SemanticReachability::keep_reachable(method, &rewritten),
                folded.get(),
            )
        }
    }

    fn track_assign(
        emitted: &SemanticStatement,
        local_definitions: &mut Definitions,
        copied_frame_slots: &mut HashMap<(i32, i64), (Arc<SemanticExpression>, TypeKey, i64)>,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &emitted.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                local_definitions.insert(*id, value.clone());
            } else {
                copied_frame_slots.clear();
            }
        }

        let has_other_call = SemanticExpressionWalk::all_statement(emitted)
            .iter()
            .any(|node| {
                matches!(node.kind, SemanticExpressionKind::Call { .. })
                    || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call.") && !Self::is_memcpy_name(name))
            });
        if has_other_call {
            copied_frame_slots.clear();
        }
    }

    // ---- FindCopies / CopySite ----

    fn find_copies(
        method: &SemanticMethod,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &Cursors,
    ) -> Vec<CopySite> {
        let mut found: Vec<CopySite> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let Some((dest, src, size, _evidence)) = Self::try_memcpy(statement, definitions)
                else {
                    continue;
                };
                let Some((array, index, field_offset, element)) =
                    Self::try_slot(&dest, definitions, Some(lookup), Some(context), cursors)
                else {
                    continue;
                };
                if field_offset != 0 {
                    continue;
                }
                let TypeConstraint::ManagedValue {
                    ty: element_key, ..
                } = &element
                else {
                    continue;
                };
                if element_key.name.is_empty() {
                    continue;
                }
                let Some(stride) = Self::try_element_size(&element, lookup, context) else {
                    continue;
                };
                if !Self::sizes_match(stride, size) {
                    continue;
                }

                // 跳过 16 字节只对装箱对象成立。栈根加 16 是帧上的另一处位移。
                let Some((slot, extra)) = Self::try_slot_local(&src, definitions) else {
                    continue;
                };
                if extra != 0 && extra != OBJECT_HEADER {
                    continue;
                }
                if extra == OBJECT_HEADER && Self::is_stack_root(&slot, definitions) {
                    continue;
                }

                let slot_id = match &slot.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                found.push(CopySite {
                    array,
                    index,
                    slot,
                    element_type: element.clone(),
                    slot_id,
                    destination: Some(dest),
                });
            }
        }
        found
    }

    /// 转发 F2 `ArrayAddressing::try_slot`（initial_offset=0，见文件头）。
    /// 返回 (array, index, field_offset, element_type)：F2 版返回 owned 表达式，
    /// 本文件调用点惯用 `Arc`，此处包一层 `Arc::new`（值相同，引用为新分配）。
    fn try_slot(
        address: &SemanticExpression,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: &Cursors,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        i64,
        TypeConstraint,
    )> {
        let (array, index, field_offset, element) =
            ArrayAddressing::try_slot(address, 0, definitions, lookup, context, Some(cursors))?;
        Some((Arc::new(array), Arc::new(index), field_offset, element))
    }

    /// C# `TryFindIncomingSretDest`（476–523 行）+ `TryRewriteIncomingSretReturn`（394–474 行）。
    /// （此前 splice 误删了该函数后半，现按 C# 原文恢复；`is_sret_load` 返回槽即 returnSlot。）
    fn try_find_incoming_sret_dest(
        statements: &[SemanticStatement],
        definitions: &Definitions,
        return_slot: Option<&Arc<SemanticExpression>>,
        returned: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut incoming: Option<Arc<SemanticExpression>> = None;
        let mut typed: Option<Arc<SemanticExpression>> = None;
        for statement in statements {
            if let Some(root) = Self::try_sret_destination(statement, definitions, returned) {
                if Self::is_incoming_sret_slot(&root) {
                    incoming = Some(root);
                } else if Self::is_typed_return_slot(&root, returned) {
                    typed = Some(root);
                }
            }
        }
        if let Some(found) = incoming {
            return Some(found);
        }
        if let Some(found) = typed {
            return Some(found);
        }
        if let Some(slot) = return_slot {
            let root = Self::root_slot(slot, definitions);
            if Self::is_incoming_sret_slot(&root) || Self::is_typed_return_slot(&root, returned) {
                return Some(root);
            }
        }
        None
    }

    fn try_rewrite_incoming_sret_return(
        block: &SemanticBlock,
        return_type: &TypeConstraint,
        definitions: &Definitions,
    ) -> Option<Arc<[SemanticStatement]>> {
        let statements = &block.statements;
        if statements.is_empty() {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: returned, .. } = return_type else {
            return None;
        };
        let SemanticStatementKind::Return { value: Some(value) } = &statements.last().unwrap().kind
        else {
            return None;
        };
        let return_evidence = statements.last().unwrap().evidence.clone();
        let return_slot = Self::is_sret_load(value);
        let dest = Self::try_find_incoming_sret_dest(
            statements,
            definitions,
            return_slot.as_ref(),
            returned,
        )?;

        // 构造函数已经是返回值：删掉指向 dest 的全 0 sret 缓冲清零写。
        let constructor_basis = match &return_slot {
            Some(slot) => Self::root_slot(slot, definitions),
            None => value.clone(),
        };
        if Self::is_returned_constructor(&constructor_basis, returned) {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut dropped = false;
            for statement in statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                    && let Some((_stored_value, store_dest)) = Self::try_parse_sret_store(statement)
                    && Self::same_sret_slot(&Self::root_slot(&store_dest, definitions), &dest)
                    && Self::is_zero_fill(statement)
                {
                    dropped = true;
                    continue;
                }
                kept.push(statement.clone());
            }
            if !dropped {
                return None;
            }
            return Some(Arc::from(kept));
        }

        if Self::is_typed_return_slot(&dest, returned)
            && !Self::is_whole_returned_value(value, returned)
            && (return_slot.is_none()
                || !Self::same_sret_slot(
                    &Self::root_slot(return_slot.as_ref().unwrap(), definitions),
                    &dest,
                )
                || matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
        {
            let mut body: Vec<SemanticStatement> = statements.to_vec();
            let last_index = body.len() - 1;
            body[last_index] = SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(dest.clone()),
                },
                evidence: return_evidence,
            };
            // C# 返回 `!ReferenceEquals(value, dest)`；Rust 以值不等承担。
            if value != &dest {
                return Some(Arc::from(body));
            }
            return None;
        }

        if let Some(slot) = &return_slot
            && !Self::same_sret_slot(&Self::root_slot(slot, definitions), &dest)
        {
            let mut body: Vec<SemanticStatement> = statements.to_vec();
            let last_index = body.len() - 1;
            body[last_index] = SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.compound"),
                            arguments: Arc::from(vec![(*dest).clone()]),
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
                        return_evidence.clone(),
                    ))),
                },
                evidence: return_evidence,
            };
            return Some(Arc::from(body));
        }
        None
    }

    /// C# `TryElementSize`（1185–1190 行，已在 array_addressing 导出）+ `SizesMatch`（1192–1193 行）。
    fn try_element_size(
        element: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        ArrayAddressing::try_element_stride(element, Some(lookup), Some(context))
    }

    fn sizes_match(stride: i32, size: i64) -> bool {
        stride as i64 == size
            || (stride > 0 && size > (stride as i64) && size - (stride as i64) < 8 && size % 8 == 0)
    }

    /// sret 槽上的写：还没收成字段时是 `store.*(v, x8, off)`，之后是 `slot.field = v`。两种都要认。
    fn try_sret_destination(
        statement: &SemanticStatement,
        definitions: &Definitions,
        returned: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
            && let Some((_value, stored_dest)) = Self::try_parse_sret_store(statement)
        {
            return Some(Self::root_slot(&stored_dest, definitions));
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &target.kind
        {
            let dest = Self::unwrap_field_receiver(receiver);
            if matches!(&dest.kind, SemanticExpressionKind::Local { .. })
                && Self::is_typed_return_slot(&dest, returned)
            {
                return Some(dest);
            }
            let root = Self::root_slot(&dest, definitions);
            if Self::is_typed_return_slot(&root, returned) || Self::is_incoming_sret_slot(&root) {
                return Some(root);
            }
        }
        None
    }

    fn unwrap_field_receiver(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = receiver.clone();
        }
        current
    }

    fn root_slot(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        SemanticDefinitions::deref(expression, definitions)
    }

    fn is_plausible_sret_source(expression: &SemanticExpression, returned: &TypeKey) -> bool {
        if Self::is_incoming_sret_slot(expression) {
            return false;
        }
        let type_ok = matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. }
            if TypeKey::same_definition(ty, returned));
        let object_ok = matches!(&expression.kind, SemanticExpressionKind::NewObject { object_type, .. }
            if TypeKey::same_definition(object_type, returned));
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
        ) && (type_ok || object_ok)
    }

    /// 局部不算：降层把 q 寄存器那 16 字节的一段也定成整颗值类型，返回它可能只是一段。
    fn is_whole_returned_value(value: &SemanticExpression, returned: &TypeKey) -> bool {
        matches!(
            value.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) && Self::is_plausible_sret_source(value, returned)
    }

    fn is_returned_constructor(value: &SemanticExpression, returned: &TypeKey) -> bool {
        matches!(&value.kind, SemanticExpressionKind::NewObject { object_type, .. }
            if TypeKey::same_definition(object_type, returned))
    }

    fn is_zero_fill(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return false;
        };
        let mut limit = arguments.len();
        if limit >= 3
            && matches!(
                arguments[limit - 1].kind,
                SemanticExpressionKind::Constant { .. }
            )
        {
            limit -= 1;
        }
        let mut saw_value = false;
        for argument in &arguments[..limit] {
            if matches!(
                argument.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Unknown { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) {
                continue;
            }
            if SemanticConstants::try_int64(argument) != Some(0) {
                return false;
            }
            saw_value = true;
        }
        saw_value
    }

    fn is_typed_return_slot(expression: &SemanticExpression, returned: &TypeKey) -> bool {
        matches!((&expression.kind, &expression.ty),
            (SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. },
             TypeConstraint::ManagedValue { ty, .. }) if TypeKey::same_definition(ty, returned))
    }

    fn is_incoming_sret_slot(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "runtime.structure_return")
            || matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. }
                if reason.starts_with("未绑定的 SSA live-in x8#"))
    }

    /// 大于 16 字节的值类型 getter 走 AAPCS64 sret：已经有 `v = this.field`，clang 再按 16 字节写进 x8，
    /// 最后 `return load.compound(x8)`。源码就是 `return this.field`。
    fn try_rewrite_sret_of_whole_value(
        block: &SemanticBlock,
        return_type: &TypeConstraint,
        definitions: &Definitions,
    ) -> Option<Arc<[SemanticStatement]>> {
        let statements = &block.statements;
        if statements.len() < 2 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: returned, .. } = return_type else {
            return None;
        };
        let SemanticStatementKind::Return { value: Some(value) } = &statements.last().unwrap().kind
        else {
            return None;
        };
        let slot = Self::is_sret_load(value)?;

        let mut copied: Option<Arc<SemanticExpression>> = None;
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut saw_store = false;
        for statement in statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::Return { .. }) {
                continue;
            }

            if let SemanticStatementKind::Assign {
                target,
                value: assigned,
            } = &statement.kind
                && let SemanticExpressionKind::Local { .. } = &target.kind
            {
                if let SemanticExpressionKind::Field {
                    receiver: field_receiver,
                    ..
                } = &assigned.kind
                    && matches!(&assigned.ty, TypeConstraint::ManagedValue { ty: field_type, .. }
                        if TypeKey::same_definition(field_type, returned))
                {
                    copied = Some(Self::peel_copied(assigned, definitions));
                    receiver = field_receiver.clone();
                    continue;
                }

                if let Some(from) = Self::is_piece_load(assigned)
                    && (receiver.is_none()
                        || Self::same_receiver(&from, receiver.as_ref().unwrap()))
                {
                    if receiver.is_none() {
                        receiver = Some(from);
                    }
                    continue;
                }

                return None;
            }

            let Some((_stored, dest)) = Self::try_parse_sret_store(statement) else {
                return None;
            };
            if !Self::same_sret_slot(&dest, &slot) {
                return None;
            }
            saw_store = true;
            let stored = &statement_store_value(statement)?;
            if matches!(&stored.ty, TypeConstraint::ManagedValue { ty: stored_type, .. }
                if TypeKey::same_definition(stored_type, returned))
            {
                copied = Some(Self::peel_copied(stored, definitions));
                if let SemanticExpressionKind::Field {
                    receiver: field_receiver,
                    ..
                } = &copied.as_ref().unwrap().kind
                    && receiver.is_none()
                {
                    receiver = field_receiver.clone();
                }
            }
        }

        if !saw_store {
            return None;
        }
        let copied = copied?;
        Some(Arc::from(vec![SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(copied),
            },
            evidence: statements.last().unwrap().evidence.clone(),
        }]))
    }

    fn peel_copied(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if matches!(current.kind, SemanticExpressionKind::Field { .. }) {
            current
        } else {
            expression.clone()
        }
    }

    /// 包装结构体 / 同体积值类型的 sret 返回：clang 先把内层 `GetEnumerator()` 写进临时槽，
    /// 再 `memcpy(sret, tmp, sizeof(T))`，最后 `return load.compound(sret)`。
    fn try_rewrite_sret_call_copy(
        block: &SemanticBlock,
        return_type: &TypeConstraint,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<[SemanticStatement]>> {
        let statements = &block.statements;
        if statements.len() < 2 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: returned, .. } = return_type else {
            return None;
        };
        let SemanticStatementKind::Return { value: Some(value) } = &statements.last().unwrap().kind
        else {
            return None;
        };
        let slot = Self::try_sret_result(value)?;

        let mut source: Option<Arc<SemanticExpression>> = None;
        let mut memcpy_size: Option<i64> = None;
        let mut saw_memcpy = false;
        for statement in statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::Return { .. }) {
                continue;
            }
            if Self::is_ignorable_sret_prologue(statement, definitions) {
                continue;
            }
            if let Some(call) = Self::try_discarded_value_call(statement, lookup) {
                if source.is_some() {
                    return None;
                }
                source = Some(call);
                continue;
            }
            if let Some((dest, src, size, _evidence)) =
                Self::try_memcpy_operands_statement(statement, definitions)
                && Self::is_sret_wrapper_copy(&dest, &src, &slot, definitions)
            {
                if saw_memcpy {
                    return None;
                }
                saw_memcpy = true;
                memcpy_size = size;
                continue;
            }
            return None;
        }

        let source = source?;
        let call_type: Option<TypeConstraint> = match &source.ty {
            TypeConstraint::ManagedValue { .. } => Some(source.ty.clone()),
            _ => {
                let SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } = &source.kind
                else {
                    return None;
                };
                let shim = ReturnsShim(lookup);
                let returns: &dyn IMethodReturnTypeLookup = &shim;
                returns.method_return_type(method)
            }
        };
        let (inner_type, call_constraint) = match &call_type {
            Some(TypeConstraint::ManagedValue { ty, .. }) => {
                (ty.clone(), call_type.clone().unwrap())
            }
            _ => return None,
        };

        let return_size = lookup.unboxed_instance_size(returned, Some(context));
        let inner_size = lookup.unboxed_instance_size(&inner_type, Some(context));
        let header = Self::header_size(lookup);
        if let Some(copied) = memcpy_size
            && !Self::size_agrees(Some(copied), return_size, header)
            && !Self::size_agrees(Some(copied), inner_size, header)
        {
            return None;
        }
        if !saw_memcpy && !Self::sizes_compatible(return_size, inner_size, header) {
            return None;
        }

        let inner = if matches!(source.ty, TypeConstraint::ManagedValue { .. }) {
            source.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: source.kind.clone(),
                ty: call_constraint,
                evidence: source.evidence.clone(),
            })
        };
        let result = if TypeKey::same_definition(&inner_type, returned) {
            inner
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: returned.clone(),
                    arguments: Arc::from(vec![SemanticExpression::clone(&*inner)]),
                    parameter_types: Arc::from(vec![inner.ty.clone()]),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                return_type.clone(),
                statements.last().unwrap().evidence.clone(),
            ))
        };
        Some(Arc::from(vec![SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(result),
            },
            evidence: statements.last().unwrap().evidence.clone(),
        }]))
    }

    fn is_ignorable_sret_prologue(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> bool {
        let SemanticStatementKind::Assign {
            value: assigned, ..
        } = &statement.kind
        else {
            return false;
        };
        let value = SemanticDefinitions::deref(assigned, definitions);
        super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(&value)
            || super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(assigned)
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || matches!(&assigned.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn try_discarded_value_call(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let candidate = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            _ => return None,
        };
        if !matches!(candidate.kind, SemanticExpressionKind::Call { .. }) {
            return None;
        }
        if matches!(&candidate.ty, TypeConstraint::ManagedValue { ty, .. } if !ty.name.is_empty()) {
            return Some(candidate.clone());
        }
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &candidate.kind
        else {
            return None;
        };
        let shim = ReturnsShim(lookup);
        let returns: &dyn IMethodReturnTypeLookup = &shim;
        if matches!(
            returns.method_return_type(method),
            Some(TypeConstraint::ManagedValue { .. })
        ) {
            return Some(candidate.clone());
        }
        None
    }

    fn sizes_compatible(left: Option<i32>, right: Option<i32>, header: Option<i64>) -> bool {
        let (Some(first), Some(second)) = (left, right) else {
            return false;
        };
        if first <= 0 || second <= 0 {
            return false;
        }
        Self::sizes_match(first, second as i64)
            || header.is_some_and(|header| {
                header > 0
                    && (Self::sizes_match(first + header as i32, second as i64)
                        || Self::sizes_match(first, second as i64 + header))
            })
    }

    /// 包装结构体返回既可能是 `load.compound(sret)`，也可能是 `return (KeyEnumerator)inner`。
    fn try_sret_result(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        if let Some(slot) = Self::is_sret_load(expression) {
            return Some(slot);
        }
        let peeled = Self::peel_return_coercion(&Arc::new(expression.clone()));
        if matches!(peeled.kind, SemanticExpressionKind::Local { .. }) {
            return Some(peeled);
        }
        None
    }

    fn peel_return_coercion(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "cast" | "int_convert" | "uint_convert") =>
                {
                    current = operand.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "abi.return_cast" | "cast")
                    && arguments.len() == 1 =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                _ => return current,
            }
        }
    }

    /// 包装 ctor 的 memcpy：dest/src 是 sret 槽、inner 局部，或帧上那颗临时（`sp+8`）。方向会被 clang 换。
    fn is_sret_wrapper_copy(
        dest: &Arc<SemanticExpression>,
        src: &Arc<SemanticExpression>,
        slot: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::is_dummy_dest(dest, definitions)
            || Self::same_sret_slot(dest, slot)
            || Self::same_sret_slot(src, slot)
            || Self::is_frame_copy_operand(dest, definitions)
            || Self::is_frame_copy_operand(src, definitions)
    }

    fn is_frame_copy_operand(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        if super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(&current)
            || super::frame_pointer_address_folding::FramePointerAddressFolding::is_frame_address(&current)
        {
            return true;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        if !matches!(operator.as_ref(), "+" | "-" | "add" | "sub") {
            return false;
        }
        let left_derefed = SemanticDefinitions::deref(left, definitions);
        let right_derefed = SemanticDefinitions::deref(right, definitions);
        super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(&left_derefed)
            || super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(&right_derefed)
            || super::frame_pointer_address_folding::FramePointerAddressFolding::is_frame_address(&left_derefed)
            || super::frame_pointer_address_folding::FramePointerAddressFolding::is_frame_address(&right_derefed)
    }

    fn is_sret_load(expression: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown") || arguments.is_empty() {
            return None;
        }
        if arguments.len() >= 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return None;
        }
        let dest = &arguments[0];
        let dest_ok = matches!(
            dest.kind,
            SemanticExpressionKind::Unknown { .. } | SemanticExpressionKind::Local { .. }
        ) || matches!(&dest.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized" | "runtime.structure_return"))
            || matches!(&dest.kind, SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::Null | ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0)));
        dest_ok.then(|| Arc::new(dest.clone()))
    }

    fn is_piece_load(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if matches!(name.as_ref(), "load.compound" | "load.unknown")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]).is_some()
        {
            return Some(Arc::new(arguments[0].clone()));
        }
        None
    }

    fn try_parse_sret_store(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") || arguments.len() < 2 {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        if name.as_ref() == "store.compound"
            && arguments.len() >= 3
            && !matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. })
        {
            return Some((value, Arc::new(arguments[2].clone())));
        }
        let destination = Arc::new(arguments[1].clone());
        if matches!(
            destination.kind,
            SemanticExpressionKind::Unknown { .. } | SemanticExpressionKind::Local { .. }
        ) || arguments.len() >= 3
        {
            return Some((value, destination));
        }
        None
    }

    fn same_sret_slot(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if std::ptr::eq(left, right) {
            return true;
        }
        if SemanticDefinitions::structurally_equal(
            &Arc::new(left.clone()),
            &Arc::new(right.clone()),
        ) {
            return true;
        }
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first, .. },
                SemanticExpressionKind::Local { id: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Unknown {
                    reason: left_reason,
                    ..
                },
                SemanticExpressionKind::Unknown {
                    reason: right_reason,
                    ..
                },
            ) => left_reason == right_reason,
            _ => false,
        }
    }

    fn same_receiver(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        Self::same_sret_slot(left, right)
            || matches!((&left.kind, &right.kind),
                (SemanticExpressionKind::Parameter { index: first, .. },
                 SemanticExpressionKind::Parameter { index: second, .. }) if first == second)
    }

    fn same_value_type(ty: &TypeConstraint, key: &TypeKey) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: named, .. } if TypeKey::same_definition(named, key))
    }

    fn same_value_type_pair(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        matches!((left, right),
            (TypeConstraint::ManagedValue { ty: a, .. }, TypeConstraint::ManagedValue { ty: b, .. })
                if TypeKey::same_definition(a, b))
    }
}

fn statement_store_value(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return None;
    };
    arguments.first().map(|arg| Arc::new(arg.clone()))
}

/// `lookup as IMethodReturnTypeLookup` 的承担（同 LocalTypeSolver 的 ReturnsFromFields 模式）：
/// 委托到同一适配器在 `IInstanceFieldLookup` 上的同名返回类型方法。
struct ReturnsShim<'a>(&'a dyn IInstanceFieldLookup);

impl IMethodReturnTypeLookup for ReturnsShim<'_> {
    fn method_return_type(&self, method: &MethodKey) -> Option<TypeConstraint> {
        self.0.method_return_type(method)
    }
    fn method_return_type_in_scope(&self, method: &MethodKey) -> Option<TypeConstraint> {
        self.0.method_return_type_in_scope(method)
    }
    fn method_parameter_types(&self, method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        self.0.method_parameter_types(method)
    }
    fn method_parameter_types_in_scope(&self, method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        self.0.method_parameter_types_in_scope(method)
    }
    fn method_is_static(&self, method: &MethodKey) -> Option<bool> {
        self.0.method_is_static(method)
    }
}

// ---------------------------------------------------------------------------
// memcpy / memset 机制与值来源判定
// ---------------------------------------------------------------------------

impl ValueTypeCopyFolding {
    fn try_memcpy(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        i64,
        EvidenceSet,
    )> {
        let call = Self::try_unknown_call(statement)?;
        let arguments = Self::copy_call_arguments(&call);
        if arguments.len() < 3 {
            return None;
        }
        let derefed_size_arg =
            SemanticDefinitions::deref(&Arc::new(arguments[2].clone()), definitions);
        let size = SemanticConstants::try_int64(&derefed_size_arg)?;
        if !(8..=4096).contains(&size) {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            size,
            call.evidence.clone(),
        ))
    }

    fn try_unknown_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            _ => return None,
        };
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if Self::is_memcpy_name(name))
        {
            return Some(value.clone());
        }
        None
    }

    fn is_memcpy_name(name: &str) -> bool {
        matches!(
            name,
            "call.unknown"
                | "call.indirect"
                | "call.memcpy"
                | "memcpy"
                | "call.memmove"
                | "memmove"
        )
    }

    fn is_memset_name(name: &str) -> bool {
        matches!(name, "call.memset" | "memset")
    }

    /// 直接 ABI 末尾的隐藏 `MethodInfo*` 会夹在 memcpy/memset 实参里，把 size 挤到后面。剥掉再按 (dest, src, size) 认。
    fn copy_call_arguments(call: &Arc<SemanticExpression>) -> Arc<[SemanticExpression]> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return Arc::from(Vec::new());
        };
        super::method_info_call_folding::MethodInfoCallFolding::without_compiler_hidden_method_info_list(
            arguments.clone(),
        )
    }

    fn try_memcpy_operands_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Option<i64>,
        EvidenceSet,
    )> {
        let call = Self::try_unknown_call(statement)?;
        Self::try_memcpy_operands_call(&call, definitions)
    }

    fn try_memcpy_operands_expression(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Option<i64>,
    )> {
        let call = expression;
        if !matches!(&call.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if Self::is_memcpy_name(name))
        {
            return None;
        }
        Self::try_memcpy_operands_call(call, definitions)
            .map(|(dest, src, size, _evidence)| (dest, src, size))
    }

    fn try_memcpy_operands_call(
        call: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Option<i64>,
        EvidenceSet,
    )> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &call.kind else {
            return None;
        };
        let arguments = Self::copy_call_arguments(call);
        if arguments.len() < 2 {
            return None;
        }

        // sret 常把 dest 省掉，只剩 (src, size)。三实参以上才是 (dest, src, size)。
        if arguments.len() >= 3 && !Self::looks_like_size(&arguments[1], definitions) {
            let dest = Arc::new(arguments[0].clone());
            let src = Arc::new(arguments[1].clone());
            let mut size: Option<i64> = None;
            if let Some(measured) = SemanticConstants::try_int64(&SemanticDefinitions::deref(
                &Arc::new(arguments[2].clone()),
                definitions,
            )) && (4..=4096).contains(&measured)
            {
                size = Some(measured);
            }
            // 值类型拷贝搬的是 sizeof(T)，大小是编译期常数。没认出名字的调用第三格不是常数时就不是那次 memcpy。
            if size.is_some() || !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
                return Some((dest, src, size, call.evidence.clone()));
            }
            return None;
        }

        let dest = Arc::new(SemanticExpression::new(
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
            call.ty.clone(),
            call.evidence.clone(),
        ));
        let src = Arc::new(arguments[0].clone());
        let mut size: Option<i64> = None;
        if let Some(only) = SemanticConstants::try_int64(&SemanticDefinitions::deref(
            &Arc::new(arguments[1].clone()),
            definitions,
        )) && (4..=4096).contains(&only)
        {
            size = Some(only);
        }
        if Self::looks_like_size(&arguments[1], definitions) {
            Some((dest, src, size, call.evidence.clone()))
        } else {
            None
        }
    }

    fn looks_like_size(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        SemanticConstants::try_int64(&SemanticDefinitions::deref(
            &Arc::new(expression.clone()),
            definitions,
        ))
        .is_some_and(|size| (4..=4096).contains(&size))
    }

    fn is_shared_return_slot(dest: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let peeled = Self::peel_pointer(dest);
        if matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return")
        {
            return true;
        }
        let derefed = SemanticDefinitions::deref(&peeled, definitions);
        matches!(&Self::peel_pointer(&derefed).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "runtime.shared_return")
    }

    fn is_dummy_dest(dest: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        // dest 是要写入的地址。局部即使写成过 `x = default`，memcpy(x, src) 仍是给 x 赋值。
        if matches!(
            dest.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return false;
        }
        let current = Self::peel_pointer(dest);
        if matches!(
            current.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return false;
        }
        let current = SemanticDefinitions::deref(&current, definitions);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
            || matches!(current.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(&current.kind, SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::Null)
                    || matches!(value, ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0)))
    }

    fn size_agrees(memcpy_size: Option<i64>, type_size: Option<i32>, header: Option<i64>) -> bool {
        let (Some(copied), Some(measured)) = (memcpy_size, type_size) else {
            // 一边量不到：dest 已是 dummy、src 已是值类型，按 ABI 这就是整颗搬。
            return true;
        };
        if measured <= 0 {
            return true;
        }
        if Self::sizes_match(measured, copied) {
            return true;
        }
        // metadata 的 instance_size 有的版本已经是未装箱体积，再减头会少 16；memcpy 用的一直是 sizeof(T)。
        header.is_some_and(|header| {
            header > 0
                && (Self::sizes_match(measured + header as i32, copied)
                    || Self::sizes_match(measured, copied + header))
        })
    }

    fn header_size(lookup: &dyn IInstanceFieldLookup) -> Option<i64> {
        // NOTE(port): C# `lookup as IStaticFieldLookup` 取 ObjectHeaderSize；Rust 侧
        // IInstanceFieldLookup 无此入口（dyn 擦除不可达），保守返回 None（SizeAgrees 走无头分支）。
        let _ = lookup;
        None
    }

    /// 先认 src 自己的值类型；认不出时（未定型局部）再用 dest 的类型和 memcpy 体积。
    fn try_copy_source(
        src: &Arc<SemanticExpression>,
        dest: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        size: Option<i64>,
        cursors: &Cursors,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if let Some((value, ty)) = Self::try_value_source(src, definitions, lookup, context)
            && Self::size_agrees(
                size,
                lookup.unboxed_instance_size(&ty, Some(context)),
                Self::header_size(lookup),
            )
        {
            return Some((value, ty));
        }

        if let Some((_dest_value, dest_type)) =
            Self::try_value_source(dest, definitions, lookup, context)
            && Self::size_agrees(
                size,
                lookup.unboxed_instance_size(&dest_type, Some(context)),
                Self::header_size(lookup),
            )
        {
            if let Some(value) = Self::try_assignable_location(src, definitions) {
                return Some((value, dest_type));
            }
            if let Some(value) =
                Self::try_element_location(src, &dest_type, definitions, lookup, context, cursors)
            {
                return Some((value, dest_type));
            }
        }

        if let Some((_getter, Some(property_type))) =
            Self::try_property_getter(dest, definitions, lookup, context)
            && Self::size_agrees(
                size,
                lookup.unboxed_instance_size(&property_type, Some(context)),
                Self::header_size(lookup),
            )
            && let Some(value) = Self::try_assignable_location(src, definitions)
        {
            return Some((value, property_type));
        }

        None
    }

    fn try_value_source(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        // 先看表达式自己：局部写过 `x = default` 之后还会被改字段，再 Deref 会把源收成 Default()。
        let current = Self::peel_pointer(expression);
        if !Self::holds_address(&current, lookup, context)
            && let Some(typed) = Self::try_typed_value(&current, lookup, context)
        {
            return Some(typed);
        }

        let current = Self::peel_pointer(&SemanticDefinitions::deref(expression, definitions));
        if let Some(typed) = Self::try_typed_value(&current, lookup, context) {
            return Some(typed);
        }

        // 值类型实例方法的 this 是指向自身的指针；只有接收者（下标 -1）是这枚指针。
        if matches!(
            &current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && (lookup.is_value_type(context, Some(context)) == Some(true)
            || lookup
                .unboxed_instance_size(context, Some(context))
                .is_some_and(|size| size > 0))
        {
            return Some((current.clone(), context.clone()));
        }

        if let Some((owner, offset)) = Self::try_peel_offset(&current)
            && let Some(owner_type) = Self::try_owner_type(&owner, definitions, lookup, context)
        {
            let resolved_owner = if matches!(
                owner.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            ) {
                Self::peel_pointer(&SemanticDefinitions::deref(&owner, definitions))
            } else {
                Self::peel_pointer(&owner)
            };

            // FindInstanceField 对值类型宿主会递归钻入嵌套结构体的首个标量成员，丢失外层大结构体字段；
            // 当宿主是值类型时，先按直接字段表匹配偏移相等的值类型字段。
            if lookup.is_value_type(&owner_type, Some(context)) == Some(true)
                && let Some(direct_fields) =
                    lookup.value_type_instance_fields(&owner_type, Some(context))
                && !direct_fields.is_empty()
            {
                for direct in direct_fields.iter() {
                    if direct.offset as i64 == offset
                        && let TypeConstraint::ManagedValue {
                            ty: direct_type, ..
                        } = &direct.ty
                    {
                        return Some((
                            Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Field {
                                    key: direct.key.clone(),
                                    receiver: Some(resolved_owner.clone()),
                                    is_static: false,
                                },
                                direct.ty.clone(),
                                current.evidence.clone(),
                            )),
                            direct_type.clone(),
                        ));
                    }
                }
            }

            if let Some(binding) = lookup.find_instance_field(&owner_type, offset, Some(context))
                && let TypeConstraint::ManagedValue { ty: field_type, .. } = &binding.ty
            {
                return Some((
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: binding.key.clone(),
                            receiver: Some(resolved_owner.clone()),
                            is_static: false,
                        },
                        binding.ty.clone(),
                        current.evidence.clone(),
                    )),
                    field_type.clone(),
                ));
            }
        }

        // 值类型数组里一个元素的地址：只认停在元素起点上的地址。
        if matches!(
            Self::peel_pointer(expression).kind,
            SemanticExpressionKind::Binary { .. }
        ) || matches!(&Self::peel_pointer(expression).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ptr.add" | "arm64.add"))
        {
            if let Some((array, index, field_offset, element)) = Self::try_slot(
                expression,
                definitions,
                Some(lookup),
                Some(context),
                &HashMap::new(),
            ) && field_offset == 0
                && let TypeConstraint::ManagedValue {
                    ty: element_key, ..
                } = &element
                && !element_key.name.is_empty()
            {
                return Some((
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::ArrayElement {
                            array,
                            index,
                            second: None,
                            extra_indices: Arc::from(Vec::new()),
                        },
                        element.clone(),
                        expression.evidence.clone(),
                    )),
                    element_key.clone(),
                ));
            }
        }

        // 帧槽已经定成 T 之后，地址还写成 `slot` / `slot + 0`。
        // NOTE(port): FrameAddresses::try_flatten 在 Rust 侧恒返回 (expr, offset)；
        // 以根为 Local/Unknown 且位移 0 近似 C# 的成功判定。
        let (root, displacement) =
            FrameAddresses::try_flatten(expression, definitions, None, false);
        if displacement == 0
            && matches!(
                root.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Unknown { .. }
            )
            && let Some(typed) = Self::try_typed_value(
                &Self::peel_pointer(&Arc::new(root.clone())),
                lookup,
                context,
            )
        {
            return Some(typed);
        }

        None
    }

    /// 一枚通用寄存器的字装不下比它宽的值：这样一颗局部被标成了值类型，它装的是那颗值的地址。
    fn holds_address(
        expression: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { .. })
            && matches!(&expression.ty, TypeConstraint::ManagedValue { ty: held, .. }
                if crate::analysis::origins::origin_scope::OriginScope::is_general_register_word(expression) == Some(true)
                    && lookup.unboxed_instance_size(held, Some(context)).is_some_and(|size| size > 8))
    }

    fn try_typed_value(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        match &expression.kind {
            SemanticExpressionKind::Field { key, .. } => {
                if let TypeConstraint::ManagedValue { ty: field_type, .. } = &expression.ty {
                    return Some((expression.clone(), field_type.clone()));
                }
                if let Some(binding) = lookup.find_instance_field_by_name(
                    &key.declaring_type,
                    &key.name,
                    Some(context),
                ) && let TypeConstraint::ManagedValue { ty: named, .. } = &binding.ty
                {
                    return Some((
                        Arc::new(SemanticExpression {
                            kind: expression.kind.clone(),
                            ty: binding.ty.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                        named.clone(),
                    ));
                }
                None
            }
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                match &expression.ty {
                    TypeConstraint::ManagedValue { ty, .. } => {
                        Some((expression.clone(), ty.clone()))
                    }
                    _ => None,
                }
            }
            SemanticExpressionKind::Call { .. } => {
                if let TypeConstraint::ManagedValue { ty: returned, .. } = &expression.ty {
                    return Some((expression.clone(), returned.clone()));
                }
                if let Some(resolved) = Self::call_return_type(expression, lookup)
                    && let TypeConstraint::ManagedValue { ty, .. } = &resolved
                {
                    return Some((
                        Arc::new(SemanticExpression {
                            kind: expression.kind.clone(),
                            ty: resolved.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                        ty.clone(),
                    ));
                }
                None
            }
            SemanticExpressionKind::ArrayElement { .. } => match &expression.ty {
                TypeConstraint::ManagedValue { ty, .. } => Some((expression.clone(), ty.clone())),
                _ => None,
            },
            _ => None,
        }
    }

    fn call_return_type(
        call: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return None;
        };
        let shim = ReturnsShim(lookup);
        let returns: &dyn IMethodReturnTypeLookup = &shim;
        returns.method_return_type(method)
    }

    fn try_property_getter(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, Option<TypeKey>)> {
        let current = Self::peel_pointer(expression);
        let call = match &current.kind {
            SemanticExpressionKind::Call {
                arguments,
                method,
                display_name,
                ..
            } if arguments.is_empty()
                && Self::is_getter_name(
                    method
                        .as_ref()
                        .map(|m| m.name.as_ref())
                        .unwrap_or_else(|| Self::tail_name(display_name)),
                ) =>
            {
                current.clone()
            }
            _ => {
                let derefed =
                    Self::peel_pointer(&SemanticDefinitions::deref(expression, definitions));
                match &derefed.kind {
                    SemanticExpressionKind::Call {
                        arguments,
                        method,
                        display_name,
                        ..
                    } if arguments.is_empty()
                        && Self::is_getter_name(
                            method
                                .as_ref()
                                .map(|m| m.name.as_ref())
                                .unwrap_or_else(|| Self::tail_name(display_name)),
                        ) =>
                    {
                        derefed.clone()
                    }
                    _ => return None,
                }
            }
        };
        let ty = Self::try_typed_value(&call, lookup, context).map(|(_, ty)| ty);
        Some((call, ty))
    }

    fn is_getter_name(name: &str) -> bool {
        name.starts_with("get_") && name.len() > 4
    }

    fn tail_name(display: &str) -> &str {
        match display.rfind('.') {
            Some(dot) if dot + 1 < display.len() => &display[dot + 1..],
            _ => display,
        }
    }

    /// 源是数组元素的地址：按元素宽和字节游标表认成 `points[i]`；元素类型要与目的那颗值同一个定义。
    /// NOTE(port): 游标表（F2 CollectByteCursors）未导出时本判定只认结构化下标形状。
    fn try_element_location(
        address: &Arc<SemanticExpression>,
        ty: &TypeKey,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &Cursors,
    ) -> Option<Arc<SemanticExpression>> {
        let (array, index, field_offset, element) =
            Self::try_slot(address, definitions, Some(lookup), Some(context), cursors)?;
        if field_offset != 0 {
            return None;
        }
        let TypeConstraint::ManagedValue {
            ty: element_type, ..
        } = &element
        else {
            return None;
        };
        if !TypeKey::same_definition(element_type, ty) {
            return None;
        }
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            element,
            address.evidence.clone(),
        )))
    }

    /// memcpy 读的是调用那一刻 src 指着的内存。src 是只给这次拷贝用的局部、
    /// 它唯一的定义是读另一处存储时，在拷贝处代回那处存储。
    fn storage_behind_address(
        src: &Arc<SemanticExpression>,
        ty: &TypeKey,
        definitions: &Definitions,
        uses: &HashMap<i32, i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id, .. } = &src.kind else {
            return None;
        };
        if uses.get(id).copied().unwrap_or(0) != 1 {
            return None;
        }
        let definition = definitions.get(id)?;
        if !matches!(
            definition.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: held, .. } = &definition.ty else {
            return None;
        };
        if !TypeKey::same_definition(held, ty) {
            return None;
        }
        for node in SemanticExpressionWalk::all(Some(definition)) {
            match &node.kind {
                SemanticExpressionKind::Local { id: inner_id, .. }
                    if !definitions.contains_key(inner_id) =>
                {
                    return None;
                }
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. } => return None,
                _ => {}
            }
        }
        Some(definition.clone())
    }

    /// 整颗拷贝的另一端是一颗值所在的位置。
    fn try_assignable_location(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let location = Self::peel_pointer(expression);
        if matches!(
            location.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) && Self::is_value_location(&location)
        {
            return Some(location);
        }
        let location = Self::peel_pointer(&SemanticDefinitions::deref(expression, definitions));
        if matches!(
            location.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) && Self::is_value_location(&location)
        {
            return Some(location);
        }
        None
    }

    fn is_value_location(location: &SemanticExpression) -> bool {
        !ManagedArrayType::is_array(&location.ty)
            && !(matches!(location.kind, SemanticExpressionKind::Local { .. })
                && matches!(
                    location.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::NativePointer { .. }
                ))
    }

    fn try_memset_operands(
        statement: &SemanticStatement,
        definitions: &Definitions,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Option<i64>,
        EvidenceSet,
    )> {
        let call = Self::try_memset_call(statement)?;
        let arguments = Self::copy_call_arguments(&call);
        if arguments.len() < 3 {
            return None;
        }
        let dest = Arc::new(arguments[0].clone());
        let fill = SemanticDefinitions::deref(&Arc::new(arguments[1].clone()), definitions);
        let mut size: Option<i64> = None;
        if let Some(measured) = SemanticConstants::try_int64(&SemanticDefinitions::deref(
            &Arc::new(arguments[2].clone()),
            definitions,
        )) && (4..=4096).contains(&measured)
        {
            size = Some(measured);
        }
        Some((dest, fill, size, call.evidence.clone()))
    }

    fn try_memset_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => value,
            SemanticStatementKind::Assign { value, .. } => value,
            _ => return None,
        };
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if Self::is_memset_name(name))
        {
            return Some(value.clone());
        }
        None
    }

    fn try_owner_type(
        owner: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        let current = Self::peel_pointer(owner);
        if let Some(ty) = Self::try_owner_key(&current, lookup, context) {
            return Some(ty);
        }
        let current = Self::peel_pointer(&SemanticDefinitions::deref(owner, definitions));
        Self::try_owner_key(&current, lookup, context)
    }

    fn try_owner_key(
        current: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty: value, .. } = &current.ty
            && !value.name.is_empty()
        {
            return Some(value.clone());
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(reference),
            ..
        } = &current.ty
            && !reference.name.is_empty()
        {
            return Some(reference.clone());
        }
        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && let Some(TypeConstraint::ManagedReference {
                ty: Some(returned), ..
            }) = Self::call_return_type(current, lookup)
            && !returned.name.is_empty()
        {
            return Some(returned);
        }
        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && let Some(TypeConstraint::ManagedValue { ty: returned, .. }) =
                Self::call_return_type(current, lookup)
            && !returned.name.is_empty()
        {
            return Some(returned);
        }
        if let SemanticExpressionKind::Field { key, .. } = &current.kind {
            if let Some(binding) =
                lookup.find_instance_field_by_name(&key.declaring_type, &key.name, Some(context))
                && let TypeConstraint::ManagedReference {
                    ty: Some(named), ..
                } = &binding.ty
                && !named.name.is_empty()
            {
                return Some(named.clone());
            }
            if let Some(binding) =
                lookup.find_instance_field_by_name(&key.declaring_type, &key.name, Some(context))
                && let TypeConstraint::ManagedValue { ty: named, .. } = &binding.ty
                && !named.name.is_empty()
            {
                return Some(named.clone());
            }
        }
        None
    }

    fn peel_pointer(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ToPointer" | "FromPointer" | "ptr.add" | "arm64.add"
                ) && !arguments.is_empty()
                    && (arguments.len() < 2
                        || SemanticConstants::try_int64(&arguments[1]) == Some(0)) =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                _ => return current,
            }
        }
        current
    }

    // ---- 语句级改写 ----

    fn try_rewrite_definition(
        statement: &SemanticStatement,
        copies: &[CopySite],
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        let site = copies.iter().find(|copy| copy.slot_id == *id)?;
        if !Self::looks_like_stack_slot(value) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: site.element_type.clone(),
                    evidence: target.evidence.clone(),
                }),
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
                    site.element_type.clone(),
                    statement.evidence.clone(),
                )),
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn is_stack_root(local: &SemanticExpression, definitions: &Definitions) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        definitions
            .get(id)
            .is_some_and(|definition| Self::looks_like_stack_slot(definition))
    }

    fn looks_like_stack_slot(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "add" | "-" | "sub"))
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "Default")
            || matches!(value.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(value.kind, SemanticExpressionKind::Constant { .. })
    }

    fn is_zeroing_store(
        statement: &SemanticStatement,
        copies: &[CopySite],
        definitions: &Definitions,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if arguments.len() < 2 || !Self::is_zero_like(&arguments[0]) {
            return false;
        }
        let destination = if name.as_ref() == "store.compound" && arguments.len() >= 3 {
            &arguments[2]
        } else {
            &arguments[1]
        };
        Self::slot_of(&Arc::new(destination.clone()), definitions, copies).is_some()
    }

    fn try_rewrite_memcpy(
        statement: &SemanticStatement,
        copies: &[CopySite],
        definitions: &Definitions,
    ) -> Option<SemanticStatement> {
        let (dest, src, evidence) = Self::try_memcpy_call(statement)?;
        for copy in copies {
            if !Self::same_pointer(&dest, copy, definitions)
                || Self::slot_of(&src, definitions, copies)
                    .is_none_or(|found| found.slot_id != copy.slot_id)
            {
                continue;
            }
            let slot = Arc::new(SemanticExpression {
                kind: copy.slot.kind.clone(),
                ty: copy.element_type.clone(),
                evidence: copy.slot.evidence.clone(),
            });
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::ArrayElement {
                            array: copy.array.clone(),
                            index: copy.index.clone(),
                            second: None,
                            extra_indices: Arc::from(Vec::new()),
                        },
                        copy.element_type.clone(),
                        evidence.clone(),
                    )),
                    value: slot,
                },
                evidence,
            });
        }
        None
    }

    fn try_memcpy_call(
        statement: &SemanticStatement,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        EvidenceSet,
    )> {
        let call = Self::try_unknown_call(statement)?;
        let arguments = Self::copy_call_arguments(&call);
        if arguments.len() < 3 {
            return None;
        }
        let size = SemanticConstants::try_int64(&arguments[2])?;
        if size < 8 {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            call.evidence.clone(),
        ))
    }

    fn try_rewrite_return_memcpy(
        statement: &SemanticStatement,
        return_type: &TypeConstraint,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Return { value: Some(value) } = &statement.kind else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: returned, .. } = return_type else {
            return None;
        };
        let peeled = Self::peel_return_coercion(value);
        let (dest, src, _size) = Self::try_memcpy_operands_expression(&peeled, definitions)?;
        let (source, src_type) = Self::try_value_source(&src, definitions, lookup, context)?;
        if !TypeKey::same_definition(&src_type, returned) {
            return None;
        }
        let dest_root = Self::root_slot(&dest, definitions);
        if !Self::is_dummy_dest(&dest, definitions)
            && !Self::is_shared_return_slot(&dest, definitions)
            && !Self::is_incoming_sret_slot(&dest_root)
            && !Self::is_typed_return_slot(&dest_root, returned)
            && Self::try_stack_slot_local(&dest, returned, definitions).is_none()
        {
            return None;
        }
        if Arc::ptr_eq(&source, value) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(source),
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn try_rewrite_whole_struct_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &Cursors,
        uses: &HashMap<i32, i32>,
    ) -> Option<SemanticStatement> {
        let (dest, src, size, evidence) =
            Self::try_memcpy_operands_statement(statement, definitions)?;
        if Self::is_dummy_dest(&dest, definitions) {
            return None;
        }

        if let Some((src_value, src_type)) =
            Self::try_copy_source(&src, &dest, definitions, lookup, context, size, cursors)
            && let Some(dest_value) =
                Self::try_assignable_dest(&dest, &src_type, definitions, lookup, context)
        {
            let stored = Self::storage_behind_address(&src, &src_type, definitions, uses)
                .unwrap_or(src_value);
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: dest_value,
                    value: stored,
                },
                evidence,
            });
        }

        // 两边都是取值器、返回类型还没定下来：二进制仍是 sizeof(T) 整颗搬，源码就是 `X = Y`。
        if let Some((dest_value, _dest_type)) =
            Self::try_property_getter(&dest, definitions, lookup, context)
            && let Some((src_value, _src_type)) =
                Self::try_property_getter(&src, definitions, lookup, context)
        {
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: dest_value,
                    value: src_value,
                },
                evidence,
            });
        }

        None
    }

    fn try_record_copied_frame_slot(
        statement: &SemanticStatement,
        copied_frame_slots: &mut HashMap<(i32, i64), (Arc<SemanticExpression>, TypeKey, i64)>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &Cursors,
        uses: &HashMap<i32, i32>,
    ) -> bool {
        let Some((dest, src, size, _evidence)) =
            Self::try_memcpy_operands_statement(statement, definitions)
        else {
            return false;
        };
        let Some(bytes) = size else {
            return false;
        };
        let (base_expr, dest_offset) = FrameAddresses::try_flatten(&dest, definitions, None, false);
        let SemanticExpressionKind::Local { id: frame_id, .. } = &base_expr.kind else {
            return false;
        };
        let frame_id = *frame_id;
        let Some((src_value, src_type)) =
            Self::try_copy_source(&src, &dest, definitions, lookup, context, size, cursors)
        else {
            return false;
        };
        if !Self::size_agrees(
            Some(bytes),
            lookup.unboxed_instance_size(&src_type, Some(context)),
            Self::header_size(lookup),
        ) {
            return false;
        }

        // 覆盖区间有重叠的旧槽记录先失效。
        let to_remove: Vec<(i32, i64)> = copied_frame_slots
            .iter()
            .filter(|((base_id, slot_offset), (_src, _ty, slot_size))| {
                *base_id == frame_id
                    && dest_offset < *slot_offset + *slot_size
                    && *slot_offset < dest_offset + bytes
            })
            .map(|(key, _value)| *key)
            .collect();
        for key in to_remove {
            copied_frame_slots.remove(&key);
        }

        let stored =
            Self::storage_behind_address(&src, &src_type, definitions, uses).unwrap_or(src_value);
        copied_frame_slots.insert((frame_id, dest_offset), (stored, src_type, bytes));
        true
    }

    fn try_rewrite_from_copied_frame_slot(
        statement: &SemanticStatement,
        copied_frame_slots: &HashMap<(i32, i64), (Arc<SemanticExpression>, TypeKey, i64)>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        if copied_frame_slots.is_empty() {
            return None;
        }
        let (dest, src, size, evidence) =
            Self::try_memcpy_operands_statement(statement, definitions)?;
        let bytes = size?;
        if Self::is_dummy_dest(&dest, definitions) {
            return None;
        }
        let (src_base, src_offset) = FrameAddresses::try_flatten(&src, definitions, None, false);
        let SemanticExpressionKind::Local { id: frame_id, .. } = &src_base.kind else {
            return None;
        };

        for ((base_id, slot_offset), (slot_source, slot_type, slot_size)) in copied_frame_slots {
            if *base_id != *frame_id
                || src_offset < *slot_offset
                || src_offset + bytes > *slot_offset + *slot_size
            {
                continue;
            }
            let relative = src_offset - slot_offset;
            let (resolved_source, resolved_type): (Arc<SemanticExpression>, TypeKey) =
                if relative == 0 && bytes == *slot_size {
                    (slot_source.clone(), slot_type.clone())
                } else {
                    let synthetic_address = Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("ptr.add"),
                            arguments: Arc::from(vec![
                                SemanticExpression::clone(&*slot_source),
                                SemanticExpression::constant(
                                    ConstValue::I64(relative),
                                    TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Signed,
                                        evidence: evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence.clone(),
                                ),
                            ]),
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
                        TypeConstraint::NativePointer {
                            pointee: None,
                            address_space: khymics_core::ir::MemoryRegion::Stack,
                            evidence: evidence.clone(),
                        },
                        evidence.clone(),
                    ));
                    let Some((resolved, resolved_type)) =
                        Self::try_value_source(&synthetic_address, definitions, lookup, context)
                    else {
                        continue;
                    };
                    if !Self::size_agrees(
                        Some(bytes),
                        lookup.unboxed_instance_size(&resolved_type, Some(context)),
                        Self::header_size(lookup),
                    ) {
                        continue;
                    }
                    (resolved, resolved_type)
                };

            if let Some(dest_value) =
                Self::try_assignable_dest(&dest, &resolved_type, definitions, lookup, context)
            {
                return Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: dest_value,
                        value: resolved_source,
                    },
                    evidence,
                });
            }
        }
        None
    }

    /// `memset(dest, 0, sizeof(T))` → `dest = default`。
    fn try_rewrite_memset(
        statement: &SemanticStatement,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        let (dest, fill, size, evidence) = Self::try_memset_operands(statement, definitions)?;
        if !Self::is_zero_like(&fill) || Self::is_dummy_dest(&dest, definitions) {
            return None;
        }

        // 开放 T 的字段类型经常还是 Unknown / 类型参数，不能等 UnboxedInstanceSize。
        if let SemanticExpressionKind::Field { .. } = &Self::peel_pointer(&dest).kind {
            let field = Self::peel_pointer(&dest);
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: field.clone(),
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
                        field.ty.clone(),
                        evidence.clone(),
                    )),
                },
                evidence,
            });
        }

        let (dest_value, dest_type) = Self::try_value_source(&dest, definitions, lookup, context)?;
        if !Self::size_agrees(
            size,
            lookup.unboxed_instance_size(&dest_type, Some(context)),
            Self::header_size(lookup),
        ) {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: dest_value.clone(),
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
                    TypeConstraint::ManagedValue {
                        ty: dest_type,
                        evidence: dest_value.evidence.clone(),
                    },
                    evidence.clone(),
                )),
            },
            evidence,
        })
    }

    fn try_assignable_dest(
        dest: &Arc<SemanticExpression>,
        src_type: &TypeKey,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some((dest_value, dest_type)) =
            Self::try_value_source(dest, definitions, lookup, context)
            && TypeKey::same_definition(&dest_type, src_type)
        {
            return Some(dest_value);
        }

        // 属性 getter 当 dest：二进制里是 `memcpy(&this.m_X, src, sizeof(T))`，赋给取值器，发射层会写成 `X = src`。
        if let Some((dest_value, property_type)) =
            Self::try_property_getter(dest, definitions, lookup, context)
            && property_type
                .as_ref()
                .is_none_or(|property_type| TypeKey::same_definition(property_type, src_type))
        {
            return Some(dest_value);
        }

        // 栈上 `T x = default; memcpy(&x, src, sizeof(T))`：dest 局部还没定成 ManagedValue，这次写就是 `x = src`。
        // 绝不可把已定成另一种值类型的局部覆盖写成不同类型！
        if let Some(slot) = Self::try_stack_slot_local(dest, src_type, definitions) {
            return Some(Arc::new(SemanticExpression {
                kind: slot.kind.clone(),
                ty: TypeConstraint::ManagedValue {
                    ty: src_type.clone(),
                    evidence: slot.evidence.clone(),
                },
                evidence: slot.evidence.clone(),
            }));
        }

        None
    }

    fn try_stack_slot_local(
        dest: &Arc<SemanticExpression>,
        src_type: &TypeKey,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let current = Self::peel_pointer(dest);
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return None;
        };
        if let TypeConstraint::ManagedValue {
            ty: existing_type, ..
        } = &current.ty
        {
            return TypeKey::same_definition(existing_type, src_type).then(|| current.clone());
        }
        let definition = definitions.get(id)?;
        let definition = Self::peel_pointer(definition);
        if matches!(&definition.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
        {
            return Some(current.clone());
        }
        None
    }

    fn fold_whole_struct_value(
        expression: Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let peeled = Self::peel_return_coercion(&expression);
        let Some((dest, src, size)) = Self::try_memcpy_operands_expression(&peeled, definitions)
        else {
            return expression;
        };
        if !Self::is_dummy_dest(&dest, definitions) {
            return expression;
        }
        let Some((value, ty)) = Self::try_value_source(&src, definitions, lookup, context) else {
            return expression;
        };
        if Self::size_agrees(
            size,
            lookup.unboxed_instance_size(&ty, Some(context)),
            Self::header_size(lookup),
        ) || Self::same_value_type(&value.ty, &ty)
            || Self::same_value_type_pair(&value.ty, &expression.ty)
        {
            folded.set(folded.get() + 1);
            return value;
        }
        let _ = ty;
        expression
    }

    fn try_slot_local(
        source: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let mut current = Arc::new(source.clone());
        let mut extra = 0i64;
        if let Some((inner, offset)) = Self::try_peel_offset(&current) {
            current = inner;
            extra = offset;
        } else if let Some((inner, offset)) =
            Self::try_peel_offset(&SemanticDefinitions::deref(&current, definitions))
        {
            current = inner;
            extra = offset;
        }

        if matches!(current.kind, SemanticExpressionKind::Local { .. }) {
            return Some((current, extra));
        }

        let derefed = SemanticDefinitions::deref(&current, definitions);
        if matches!(derefed.kind, SemanticExpressionKind::Local { .. }) {
            return Some((derefed, extra));
        }

        if matches!(source.kind, SemanticExpressionKind::Local { .. }) {
            return Some((Arc::new(source.clone()), 0));
        }
        None
    }

    fn try_peel_offset(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    return Some((left.clone(), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    return Some((right.clone(), offset));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    return Some((Arc::new(arguments[0].clone()), offset));
                }
                if let Some(offset) = SemanticConstants::try_int64(&arguments[0]) {
                    return Some((Arc::new(arguments[1].clone()), offset));
                }
                None
            }
            _ => None,
        }
    }

    fn find_element_assignments(method: &SemanticMethod) -> Vec<ElementSite> {
        let mut found: Vec<ElementSite> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                if let Some((array, _index)) = Self::array_element_of(target) {
                    found.push(ElementSite { array });
                }
            }
        }
        found
    }

    fn array_element_of(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let mut current = expression.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::ArrayElement { array, index, .. } => {
                    return Some((array.clone(), index.clone()));
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    current = receiver.clone();
                }
                _ => return None,
            }
        }
        None
    }

    /// 值类型元素赋值已经收成 `arr[i] = local` 之后，后面那句写屏障还在。
    fn is_element_write_barrier(
        statement: &SemanticStatement,
        elements: &[ElementSite],
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &Cursors,
    ) -> bool {
        if elements.is_empty() {
            return false;
        }
        let Some(call) = Self::try_unknown_call(statement) else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return false;
        };
        if arguments.len() < 2 || !Self::is_barrier_null(&arguments[1]) {
            return false;
        }
        let Some((array, _index, field_offset, element)) = Self::try_slot(
            &arguments[0],
            definitions,
            Some(lookup),
            Some(context),
            cursors,
        ) else {
            return false;
        };
        if field_offset != 0 || !matches!(element, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        // 写屏障紧跟整段元素赋值。目的址经常是内部游标减回元素头，下标表达式对不上逻辑 i；
        // 同一数组上已经有值类型元素赋值就够了。
        elements
            .iter()
            .any(|site| Self::same_value(&site.array, &array, definitions))
    }

    fn is_copy_write_barrier(
        statement: &SemanticStatement,
        copies: &[CopySite],
        definitions: &Definitions,
    ) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.len() < 2 {
            return false;
        }
        // sincosf / 其它带浮点实参的调用不是写屏障。第二实参是 Unknown 也不算 0。
        if Self::has_float_argument(&arguments, definitions)
            || !Self::is_barrier_null(&arguments[1])
        {
            return false;
        }
        let dest = Arc::new(arguments[0].clone());
        copies
            .iter()
            .any(|copy| Self::same_pointer(&dest, copy, definitions))
            || Self::slot_of(&dest, definitions, copies).is_some()
    }

    fn has_float_argument(arguments: &[SemanticExpression], definitions: &Definitions) -> bool {
        arguments.iter().any(|argument| {
            matches!(
                SemanticDefinitions::deref(&Arc::new(argument.clone()), definitions).ty,
                TypeConstraint::Float { .. }
            )
        })
    }

    fn same_pointer(
        address: &Arc<SemanticExpression>,
        copy: &CopySite,
        definitions: &Definitions,
    ) -> bool {
        // 就是认出这一处的那个目的地址（下标可能是按字节游标配上的，这里不带布局再认一次就对不上）。
        if let Some(recognized) = &copy.destination
            && SemanticDefinitions::structurally_equal(address, recognized)
        {
            return true;
        }

        let Some((array, index, field_offset, _element)) =
            Self::try_slot(address, definitions, None, None, &HashMap::new())
        else {
            return false;
        };
        if field_offset != 0 {
            return false;
        }
        Self::same_value(&array, &copy.array, definitions)
            && Self::same_value(&index, &copy.index, definitions)
    }

    fn slot_of<'a>(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        copies: &'a [CopySite],
    ) -> Option<&'a CopySite> {
        let (local, _extra) = Self::try_slot_local(expression, definitions)?;
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return None;
        };
        copies.iter().find(|copy| copy.slot_id == *id)
    }

    fn same_value(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let left = SemanticDefinitions::deref(left, definitions);
        let right = SemanticDefinitions::deref(right, definitions);
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first, .. },
                SemanticExpressionKind::Local { id: second, .. },
            ) => first == second,
            _ => left == right,
        }
    }

    fn is_zero_like(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value,
                ConstValue::Null
                    | ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0)
                    | ConstValue::U32(0) | ConstValue::F32(0.0) | ConstValue::F64(0.0)))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "Default")
            || matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
    }

    /// `Il2CppCodeGenWriteBarrier` 的 value 是空指针。Unknown / 栈地址不是 0，不能当成屏障实参。
    fn is_barrier_null(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value,
                ConstValue::Null
                    | ConstValue::I64(0) | ConstValue::I32(0) | ConstValue::U64(0) | ConstValue::U32(0)))
    }
}
