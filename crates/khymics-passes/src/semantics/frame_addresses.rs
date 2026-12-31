//! Port of `Khymics.Decompiler/Semantics/FrameAddresses.cs` (189 lines).
//!
//! 把一个栈地址表达式摊成「根 + 常数位移」。
//!
//! NOTE(port): C# signatures use `IReadOnlyDictionary<int, SemanticExpression>`;
//! Rust uses foundation's `IndexMap<i32, Arc<SemanticExpression>>` (the
//! `Definitions` type). C# `TryFlatten` always returns `true` (root = current
//! expression, offset accumulated), so the Rust form returns `(root, offset)`
//! directly instead of `Option<…>` / `out` params.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;

/// chaseLoads 时从帧上读回来的指针的根：「(根, 位移) 那一格里存的指针」。
const RELOADED_POINTER: &str = "frame.reloaded_pointer";

pub struct FrameAddresses;

impl FrameAddresses {
    pub fn try_flatten(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        block_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        chase_loads: bool,
    ) -> (SemanticExpression, i64) {
        Self::try_flatten_inner(
            expression,
            definitions,
            block_definitions,
            chase_loads,
            &mut HashSet::new(),
        )
    }

    fn try_flatten_inner(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        block_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        chase_loads: bool,
        visited: &mut HashSet<i32>,
    ) -> (SemanticExpression, i64) {
        let mut offset: i64 = 0;
        let mut current: SemanticExpression = expression.clone();
        loop {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let id = *id;
                if !visited.insert(id)
                    || Self::try_definition(id, definitions, block_definitions).is_none_or(
                        |defined| {
                            FramePointerAddressFolding::is_lost_stack_allocation(defined)
                                || !Self::is_address_arithmetic(defined, chase_loads)
                        },
                    )
                {
                    return (current, offset);
                }
                current = Self::try_definition(id, definitions, block_definitions)
                    .expect("checked above")
                    .clone();
                continue;
            }

            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    if let Some(right_value) = SemanticConstants::try_int64(right) {
                        offset += right_value;
                        current = (**left).clone();
                        continue;
                    }
                    if let Some(left_value) = SemanticConstants::try_int64(left) {
                        offset += left_value;
                        current = (**right).clone();
                        continue;
                    }
                    return (current, offset);
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "-" | "sub") => {
                    if let Some(subtracted) = SemanticConstants::try_int64(right) {
                        offset -= subtracted;
                        current = (**left).clone();
                        continue;
                    }
                    return (current, offset);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                    if let Some(added_by) = SemanticConstants::try_int64(&arguments[1]) {
                        offset += added_by;
                        current = arguments[0].clone();
                        continue;
                    }
                    if let Some(added_by_left) = SemanticConstants::try_int64(&arguments[0]) {
                        offset += added_by_left;
                        current = arguments[1].clone();
                        continue;
                    }
                    return (current, offset);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.subtract" && arguments.len() == 2 => {
                    if let Some(subtracted_by) = SemanticConstants::try_int64(&arguments[1]) {
                        offset -= subtracted_by;
                        current = arguments[0].clone();
                        continue;
                    }
                    return (current, offset);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width: _,
                    ..
                } if chase_loads
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty() =>
                {
                    // 读出来的是那一格里存的指针，后面的位移从指针算起。
                    let mut displacement: i64 = 0;
                    if arguments.len() >= 2 {
                        match SemanticConstants::try_int64(&arguments[1]) {
                            Some(d) => displacement = d,
                            None => return (current, offset),
                        }
                    }
                    let loaded = current.clone();
                    let (slot_root, slot_offset) = Self::try_flatten_inner(
                        &arguments[0],
                        definitions,
                        block_definitions,
                        chase_loads,
                        visited,
                    );
                    let root = SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from(RELOADED_POINTER),
                            arguments: Arc::from(vec![
                                slot_root,
                                SemanticExpression::constant(
                                    ConstValue::I64(slot_offset + displacement),
                                    TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Signed,
                                        evidence: loaded.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    loaded.evidence.clone(),
                                ),
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        loaded.ty.clone(),
                        loaded.evidence.clone(),
                    );
                    return (root, offset);
                }
                _ => return (current, offset),
            }
        }
    }

    /// 两个根是不是同一块内存的起点。
    pub fn same_root(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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
                SemanticExpressionKind::Unknown { reason: a, .. },
                SemanticExpressionKind::Unknown { reason: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: an,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: bn,
                    arguments: ba,
                    ..
                },
            ) if an.as_ref() == RELOADED_POINTER
                && bn.as_ref() == RELOADED_POINTER
                && aa.len() == 2
                && ba.len() == 2 =>
            {
                Self::same_root(&aa[0], &ba[0]) && Self::same_root(&aa[1], &ba[1])
            }
            // C# `ReferenceEquals(left, right)`。
            _ => std::ptr::eq(left, right),
        }
    }

    fn try_definition<'a>(
        id: i32,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
        block_definitions: Option<&'a IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<&'a SemanticExpression> {
        if let Some(block_definitions) = block_definitions
            && let Some(defined) = block_definitions.get(&id)
        {
            return Some(defined);
        }
        definitions.get(&id).map(|d| d.as_ref())
    }

    fn is_address_arithmetic(expression: &SemanticExpression, chase_loads: bool) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                SemanticConstants::try_int64(right).is_some()
                    || (matches!(operator.as_ref(), "+" | "add")
                        && SemanticConstants::try_int64(left).is_some())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add" | "ptr.subtract")
                && arguments.len() == 2 =>
            {
                SemanticConstants::try_int64(&arguments[1]).is_some()
                    || (name.as_ref() != "ptr.subtract"
                        && SemanticConstants::try_int64(&arguments[0]).is_some())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty() =>
            {
                chase_loads
            }
            _ => false,
        }
    }
}
