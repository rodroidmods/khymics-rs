//! Port of `Khymics.Decompiler/Semantics/IntegerStackTemporaryFolding.cs` (522 lines).
//!
//! 帧上反复读写的 4 字节整数收成一颗局部。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

const CELL_BYTES: i32 = 4;

#[derive(Default)]
struct Slot {
    has_narrow_store: bool,
    has_load: bool,
    wide: bool,
    rejected: bool,
    evidence: EvidenceSet,
}

pub struct IntegerStackTemporaryFolding;

impl IntegerStackTemporaryFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let slots = Self::collect(&method, &definitions);
        if slots.is_empty() {
            return method;
        }

        let mut next_id = Self::next_local_id(&method);
        let mut locals: HashMap<(i32, i64), SemanticExpression> = HashMap::new();
        for (key, slot) in &slots {
            let width = if slot.wide { 64 } else { 32 };
            locals.insert(
                *key,
                SemanticExpression::local(
                    next_id,
                    None,
                    TypeConstraint::Integer {
                        width,
                        signedness: Signedness::Signed,
                        evidence: slot.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    slot.evidence.clone(),
                ),
            );
            next_id += 1;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                    && let Some(key) = Self::try_slot(statement, &definitions)
                    && let Some(local) = locals.get(&key)
                {
                    changed = true;
                    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    else {
                        unreachable!()
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(local.clone()),
                            value: Self::rewrite(&arguments[0], &locals, &definitions),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    continue;
                }

                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite(&expression, &locals, &definitions)
                    },
                    false,
                );
                changed |= next != *statement;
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

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn slot_for<'a>(slots: &'a mut HashMap<(i32, i64), Slot>, key: (i32, i64)) -> &'a mut Slot {
        slots.entry(key).or_default()
    }

    fn collect(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<(i32, i64), Slot> {
        let mut slots: HashMap<(i32, i64), Slot> = HashMap::new();
        let mut blocked_bases: HashSet<i32> = HashSet::new();
        // 帧上每一次访存盖住的字节（基址局部、起点、宽度）。
        let mut accesses: Vec<(i32, i64, i32)> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
                && let Some(store_access) =
                    Self::frame_access(name, arguments, *access_width, definitions)
            {
                accesses.push(store_access);
            }

            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some((address, offset, stored_value)) = Self::try_memory(statement)
                && let SemanticExpressionKind::Local {
                    id: store_basis, ..
                } = &address.kind
                && let Some(store_defined) = definitions.get(store_basis)
                && FramePointerAddressFolding::is_frame_address(store_defined)
            {
                if offset.is_none() {
                    blocked_bases.insert(*store_basis);
                } else if let Some(stored_value) = stored_value {
                    let key = (*store_basis, offset.unwrap());
                    let slot = Self::slot_for(&mut slots, key);
                    slot.evidence = stored_value.evidence.clone();
                    match &stored_value.ty {
                        TypeConstraint::Integer { width, .. } if *width <= 32 => {
                            slot.has_narrow_store = true;
                        }
                        TypeConstraint::Integer { width, .. } if *width > 32 => {
                            slot.wide = true;
                        }
                        _ => {}
                    }
                    if !Self::is_integer_temporary(&stored_value, key, definitions) {
                        slot.rejected = true;
                    }
                    Self::note_overlap(&mut slots, *store_basis, offset.unwrap(), &stored_value);
                }
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &expression.kind
                    && let Some(load_access) =
                        Self::frame_access(name, arguments, *access_width, definitions)
                {
                    accesses.push(load_access);
                }

                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                let Some((address, offset, _)) = Self::try_memory_expr(name, arguments) else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &address.kind else {
                    continue;
                };
                let Some(defined) = definitions.get(id) else {
                    continue;
                };
                if !FramePointerAddressFolding::is_frame_address(defined) {
                    continue;
                }
                if offset.is_none() {
                    blocked_bases.insert(*id);
                    continue;
                }
                let key = (*id, offset.unwrap());
                let slot = Self::slot_for(&mut slots, key);
                slot.has_load = true;
                if matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width > 32) {
                    slot.wide = true;
                }
            }
        }

        slots.retain(|key, slot| {
            slot.has_narrow_store
                && slot.has_load
                && !slot.rejected
                && !blocked_bases.contains(&key.0)
        });

        Self::drop_overlaps(&mut slots);
        Self::drop_shared_bytes(&mut slots, &accesses);
        Self::drop_address_uses(method, &mut slots, definitions);
        slots
    }

    /// 这一格的字节还被别的访存碰到时不收这一格。
    fn drop_shared_bytes(slots: &mut HashMap<(i32, i64), Slot>, accesses: &[(i32, i64, i32)]) {
        let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
        for key in keys {
            let cell = if slots[&key].wide { 8 } else { CELL_BYTES };
            let shared = accesses.iter().any(|(base, offset, width)| {
                *base == key.0
                    && Self::ranges_overlap(key.1, cell, *offset, *width)
                    && (*offset != key.1 || *width > cell)
            });
            if shared {
                slots.remove(&key);
            }
        }
    }

    /// 一次帧访存盖住的字节；不是这样的访存为 None。
    fn frame_access(
        name: &str,
        arguments: &[SemanticExpression],
        access_width: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64, i32)> {
        let (address, displacement, fallback): (&SemanticExpression, &SemanticExpression, i32) =
            match (name, arguments.len()) {
                ("load.unknown", 2) => (&arguments[0], &arguments[1], 0),
                ("store.unknown", 3) => (&arguments[1], &arguments[2], 0),
                // 成对读写没记宽度时按两个寄存器字算（宁可多盖）。
                ("load.compound", 2) => (&arguments[0], &arguments[1], 16),
                ("store.compound", 4) => (&arguments[2], &arguments[3], 16),
                _ => return None,
            };
        if !matches!(address.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &address.kind else {
            unreachable!()
        };
        let offset = SemanticConstants::try_int64(displacement)?;
        let defined = definitions.get(id)?;
        if !FramePointerAddressFolding::is_frame_address(defined) {
            return None;
        }
        let width = if access_width > 0 {
            access_width
        } else {
            fallback
        };
        if width > 0 {
            Some((*id, offset, width))
        } else {
            None
        }
    }

    /// 初值是 32 位整数，或者就是这颗槽自己加一个常数。
    fn is_integer_temporary(
        value: &SemanticExpression,
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = Self::peel_integer_cast(value);
        if !matches!(value.ty, TypeConstraint::Integer { .. }) {
            return false;
        }
        if Self::is_slot_update(&value, slot, definitions) {
            return true;
        }
        matches!(value.ty, TypeConstraint::Integer { width, .. } if width <= 32)
            && !Self::reads_slot(&value, slot, definitions)
    }

    fn is_slot_update(
        value: &SemanticExpression,
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = Self::peel_integer_cast(value);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return Self::reads_slot(&value, slot, definitions)
                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown");
        };
        if !matches!(operator.as_ref(), "+" | "-" | "+f") {
            return false;
        }
        let left = Self::peel_integer_cast(left);
        let right = Self::peel_integer_cast(right);
        (Self::reads_slot(&left, slot, definitions)
            && SemanticConstants::try_int64(&right).is_some())
            || (Self::reads_slot(&right, slot, definitions)
                && SemanticConstants::try_int64(&left).is_some())
    }

    fn peel_integer_cast(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "truncate"
                    | "sign_extend"
                    | "zero_extend"
                    | "cast"
                    | "int_convert"
                    | "uint_convert"
                    | "copy"
            ) {
                break;
            }
            current = (**operand).clone();
        }
        current
    }

    fn reads_slot(
        expression: &SemanticExpression,
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            match &node.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "load.unknown" =>
                {
                    if Self::try_slot_load(&node) == Some(slot) {
                        return true;
                    }
                }
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(defined) = definitions.get(id)
                        && matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                        && Self::try_slot_load(defined) == Some(slot)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn note_overlap(
        slots: &mut HashMap<(i32, i64), Slot>,
        basis: i32,
        offset: i64,
        value: &SemanticExpression,
    ) {
        let width = match &value.ty {
            TypeConstraint::Integer { width, .. } if *width <= 32 => CELL_BYTES,
            _ => 8,
        };
        for (key, slot) in slots.iter_mut() {
            if key.0 != basis || key.1 == offset {
                continue;
            }
            if Self::ranges_overlap(key.1, CELL_BYTES, offset, width) {
                slot.rejected = true;
            }
        }
    }

    fn drop_overlaps(slots: &mut HashMap<(i32, i64), Slot>) {
        let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
        for left in &keys {
            for right in &keys {
                if left.0 == right.0
                    && left.1 != right.1
                    && Self::ranges_overlap(left.1, CELL_BYTES, right.1, CELL_BYTES)
                {
                    slots.remove(left);
                    slots.remove(right);
                }
            }
        }
    }

    fn ranges_overlap(left: i64, left_bytes: i32, right: i64, right_bytes: i32) -> bool {
        left < right + right_bytes as i64 && right < left + left_bytes as i64
    }

    fn drop_address_uses(
        method: &SemanticMethod,
        slots: &mut HashMap<(i32, i64), Slot>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        if slots.is_empty() {
            return;
        }
        for expression in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            // 这一格的地址算出来了：别人能经它写这一格。
            if let Some(taken) = Self::taken_slot(&expression) {
                slots.remove(&taken);
                continue;
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
            else {
                continue;
            };
            let Some((address, _, _)) = Self::try_memory_expr(name, arguments) else {
                continue;
            };
            let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
            for key in keys {
                if Self::reads_slot(&address, key, definitions) {
                    slots.remove(&key);
                }
            }
        }
    }

    /// 形如 `基址 ± 常数` 的算式指向的那一格。
    fn taken_slot(expression: &SemanticExpression) -> Option<(i32, i64)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let SemanticExpressionKind::Local { id, .. } = &left.kind
                    && let Some(offset) = SemanticConstants::try_int64(right)
                {
                    return Some((*id, offset));
                }
                if let SemanticExpressionKind::Local { id, .. } = &right.kind
                    && let Some(offset) = SemanticConstants::try_int64(left)
                {
                    return Some((*id, offset));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if let SemanticExpressionKind::Local { id, .. } = &left.kind
                    && let Some(offset) = SemanticConstants::try_int64(right)
                {
                    return Some((*id, -offset));
                }
                None
            }
            _ => None,
        }
    }

    fn rewrite(
        expression: &SemanticExpression,
        locals: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            Arc::new(expression.clone()),
            &|node: Arc<SemanticExpression>| {
                if let Some(key) = Self::try_slot_load(&node)
                    && let Some(local) = locals.get(&key)
                    && definitions.get(&key.0).is_some_and(|defined| {
                        FramePointerAddressFolding::is_frame_address(defined)
                    })
                {
                    return Arc::new(local.clone());
                }
                node
            },
            false,
        )
    }

    fn try_slot(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let (address, offset, _) = Self::try_memory(statement)?;
        let offset = offset?;
        let SemanticExpressionKind::Local { id, .. } = &address.kind else {
            return None;
        };
        let defined = definitions.get(id)?;
        if FramePointerAddressFolding::is_frame_address(defined) {
            Some((*id, offset))
        } else {
            None
        }
    }

    fn try_slot_load(expression: &SemanticExpression) -> Option<(i32, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }
        let (address, offset, _) = Self::try_memory_expr(name, arguments)?;
        let SemanticExpressionKind::Local { id, .. } = &address.kind else {
            return None;
        };
        Some((*id, offset?))
    }

    fn try_memory(
        statement: &SemanticStatement,
    ) -> Option<(SemanticExpression, Option<i64>, Option<SemanticExpression>)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        Self::try_memory_expr(name, arguments)
    }

    /// 地址是帧局部、位移是常数时记下这一格。返回 (地址, 位移, 值)；值只在 store 上有意义。
    fn try_memory_expr(
        name: &str,
        arguments: &[SemanticExpression],
    ) -> Option<(SemanticExpression, Option<i64>, Option<SemanticExpression>)> {
        match name {
            "load.unknown" if arguments.len() == 2 => {
                if matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) {
                    Some((
                        arguments[0].clone(),
                        SemanticConstants::try_int64(&arguments[1]),
                        None,
                    ))
                } else {
                    None
                }
            }
            "store.unknown" if arguments.len() == 3 => {
                if matches!(arguments[1].kind, SemanticExpressionKind::Local { .. }) {
                    Some((
                        arguments[1].clone(),
                        SemanticConstants::try_int64(&arguments[2]),
                        Some(arguments[0].clone()),
                    ))
                } else {
                    None
                }
            }
            "load.compound" | "store.compound" | "load.compound_part" | "store.compound_part" => {
                // C# 返回 false 但仍设 address（供 Collect 的封基址路径用不到——
                // TryMemory 为 false 时调用方跳过）；这里同样返回 None。
                None
            }
            _ => None,
        }
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0;
        for expression in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                max = max.max(*id);
            }
        }
        max + 1
    }
}
