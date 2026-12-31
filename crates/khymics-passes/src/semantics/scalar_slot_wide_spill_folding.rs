//! Port of `Khymics.Decompiler/Semantics/ScalarSlotWideSpillFolding.cs` (128 lines).
//!
//! NOTE(port): C# finishes with `AccessPathFolding.WithBlocks` (F1); here the
//! block replacement is done directly on the mapped `SemanticMethod`, which is
//! what `WithBlocks` does (preserve everything but `Blocks`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// 跨调用溢出 v 寄存器，clang 一律按 q 写读。
pub struct ScalarSlotWideSpillFolding;

const LANE_READ: &str = "load.compound_part";

impl ScalarSlotWideSpillFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut reads: HashMap<i32, i32> = HashMap::new();
        let mut slots: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                && let Some(written) = Self::slot_of(statement)
            {
                slots.insert(written);
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(read) = Self::wide_read_slot_id(value)
            {
                reads.insert(*id, read);
            }
        }

        if slots.is_empty() {
            return method;
        }

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            for root in SemanticExpressionWalk::roots(statement) {
                for expression in SemanticExpressionWalk::all(Some(&root)) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && name.as_ref() == LANE_READ
                        && arguments.len() == 2
                    {
                        if let SemanticExpressionKind::Local { id: lanes, .. } = &arguments[0].kind
                            && let Some(from_lane) = reads.get(lanes)
                            && !(SemanticConstants::try_int64(&arguments[1]) == Some(0))
                        {
                            slots.remove(from_lane);
                        }
                        if let Some(inline) = Self::wide_read_slot_id(&arguments[0])
                            && !(SemanticConstants::try_int64(&arguments[1]) == Some(0))
                        {
                            slots.remove(&inline);
                        }
                    }
                }
            }

            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
                && matches!(name.as_ref(), "store.compound" | "store.unknown")
                && *access_width > 4
            {
                for moved in arguments.iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &moved.kind
                        && let Some(from) = reads.get(id)
                        && Self::slot_of(statement).is_none()
                    {
                        slots.remove(from);
                    }
                }
            }
        }

        if slots.is_empty() {
            return method;
        }

        let mut loads =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                // C#: `WideReadSlot(expression) is { } slot && slots.Contains(slot.Id) ? slot : expression`
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
                    && !arguments.is_empty()
                    && Self::wide_read_slot_id(&expression)
                        .is_some_and(|slot_id| slots.contains(&slot_id))
                {
                    return Arc::new(arguments[0].clone());
                }
                expression
            });

        for block in loads.blocks.iter_mut() {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                if let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                    &statements[index].kind
                    && !arguments.is_empty()
                    && let Some(slot_id) = Self::slot_of(&statements[index])
                    && slots.contains(&slot_id)
                {
                    let store = statements[index].clone();
                    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind
                    else {
                        unreachable!()
                    };
                    let value = Arc::new(arguments[0].clone());
                    let slot_expr = Self::slot_expr(&store).expect("slot present");
                    let assigned_value = Self::first_lane(&value, &slot_expr);
                    statements[index] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: slot_expr,
                            value: assigned_value,
                        },
                        evidence: store.evidence.clone(),
                    };
                }
            }
            block.statements = Arc::from(statements);
        }
        loads
    }

    fn first_lane(
        value: &Arc<SemanticExpression>,
        slot: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) {
            return value.clone();
        }
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(LANE_READ),
                arguments: Arc::from(vec![
                    (**value).clone(),
                    SemanticExpression::constant(
                        ConstValue::I64(0),
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: value.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        value.evidence.clone(),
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
            slot.ty.clone(),
            value.evidence.clone(),
        ))
    }

    /// `store.compound(v, t, 0)`，t 是 float 局部，这条写比 float 宽。
    fn slot_of(store: &SemanticStatement) -> Option<i32> {
        Self::slot_expr(store).and_then(|e| match &e.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
    }

    fn slot_expr(store: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || *access_width <= 4 || arguments.len() != 3 {
            return None;
        }
        let slot = &arguments[1];
        if !matches!(&slot.ty, TypeConstraint::Float { width: 32, .. })
            || !matches!(slot.kind, SemanticExpressionKind::Local { .. })
        {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[2]) == Some(0) {
            Some(Arc::new(slot.clone()))
        } else {
            None
        }
    }

    /// `load.compound(t, 0)`，t 是 float 局部。
    fn wide_read_slot_id(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound" || arguments.len() != 2 {
            return None;
        }
        let slot = &arguments[0];
        if !matches!(&slot.ty, TypeConstraint::Float { width: 32, .. }) {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return None;
        }
        match &slot.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }
}
