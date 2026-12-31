//! Port of `Khymics.Decompiler/Semantics/AccessPaths/MetadataSlotDerefFolding.cs`.
//!
//! 引擎一的运行时区域：metadata usage 槽地址上的零偏移读就是槽里的值。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::{AccessPathFolding, AccessPathFoldingResult};

pub struct MetadataSlotDerefFolding;

impl MetadataSlotDerefFolding {
    pub fn apply(method: SemanticMethod) -> AccessPathFoldingResult {
        let (slots, rejected) = Self::collect_slot_locals(&method);
        if crate::cached_env!("IL2CPP_TRACE_ACCESS") == Some("1") {
            let direct = method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(|s| SemanticExpressionWalk::all_statement(s))
                .filter(|e| {
                    matches!(
                        &e.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            is_slot_address: true,
                            ..
                        }
                    )
                })
                .count();
            eprintln!(
                "[slot] {}\tslotExprs={direct}\tslotLocals={}\trejected={rejected}",
                method.method,
                slots.len()
            );
        }
        let choices = Self::collect_slot_choices(&method, &slots);
        let merged = Self::collect_merged_slot_locals(&method, &slots);
        let folded = Cell::new(0i32);
        let blocks: Vec<khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements = block
                    .statements
                    .iter()
                    .map(|statement| {
                        // 各条来路给同一个局部赋不同的槽地址、汇合后只零偏移读它：赋值改成槽值，读就是这个局部。
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && merged.contains(id)
                            && matches!(
                                &value.kind,
                                SemanticExpressionKind::RuntimeIntrinsic {
                                    is_slot_address: true,
                                    ..
                                }
                            )
                        {
                            folded.set(folded.get() + 1);
                            let mut new_kind = value.kind.clone();
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                is_slot_address,
                                ..
                            } = &mut new_kind
                            {
                                *is_slot_address = false;
                            }
                            let new_value = Arc::new(SemanticExpression {
                                kind: new_kind,
                                ty: value.ty.clone(),
                                evidence: value.evidence.clone(),
                            });
                            return khymics_core::ir::SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: new_value,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } = &expression.kind
                                && name.as_ref() == "load.unknown"
                                && Self::is_zero_offset_read(arguments)
                                && !arguments.is_empty()
                                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                                && merged.contains(id)
                            {
                                return Arc::new(arguments[0].clone());
                            }
                            Self::deref(expression, &slots, &choices, &folded)
                        })
                    })
                    .collect();
                khymics_core::ir::SemanticBlock {
                    id: block.id,
                    statements,
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        let folded = folded.get();
        if folded == 0 {
            AccessPathFoldingResult { method, folded: 0 }
        } else {
            AccessPathFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    /// 槽地址局部：每一次赋值要么是同一个槽地址 intrinsic，要么是另一个同槽的槽地址局部。
    /// 乐观不动点：先把只由这两种值写的局部都当候选，再反复剔除抄了非候选、或两路槽不一致的，直到稳定。
    fn collect_slot_locals(
        method: &SemanticMethod,
    ) -> (IndexMap<i32, Arc<SemanticExpression>>, i32) {
        let mut values: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    values.entry(*id).or_default().push(value.clone());
                }
            }
        }
        let mut candidates: HashSet<i32> = values
            .iter()
            .filter(|(_, list)| {
                list.iter().all(|v| {
                    matches!(
                        &v.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            is_slot_address: true,
                            ..
                        }
                    ) || matches!(v.kind, SemanticExpressionKind::Local { .. })
                })
            })
            .map(|(id, _)| *id)
            .collect();
        let mut rejected = values.len() as i32 - candidates.len() as i32;
        let mut slot_of: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        loop {
            let mut changed = false;
            for id in candidates.clone().into_iter().collect::<Vec<_>>() {
                let mut slot: Option<Arc<SemanticExpression>> = None;
                let mut consistent = true;
                for value in &values[&id] {
                    let source: Option<Arc<SemanticExpression>> = match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(value.clone()),
                        SemanticExpressionKind::Local { id: copied, .. } => {
                            if candidates.contains(copied) {
                                slot_of.get(copied).cloned()
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let SemanticExpressionKind::Local { id: other, .. } = &value.kind
                        && !candidates.contains(other)
                    {
                        consistent = false;
                        break;
                    }
                    let Some(source) = source else {
                        continue;
                    };
                    if slot.is_none() {
                        slot = Some(source);
                    } else if !Self::same_slot(slot.as_ref().unwrap(), &source) {
                        consistent = false;
                        break;
                    }
                }
                if !consistent {
                    candidates.remove(&id);
                    slot_of.shift_remove(&id);
                    rejected += 1;
                    changed = true;
                } else if let Some(slot) = slot
                    && !slot_of.contains_key(&id)
                {
                    slot_of.insert(id, slot);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        (slot_of, rejected)
    }

    /// 每次赋值都是一个槽地址、但各次的槽不同，而所有使用都是零偏移读的局部。
    fn collect_merged_slot_locals(
        method: &SemanticMethod,
        slots: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashSet<i32> {
        let mut assigned_slots: IndexMap<i32, bool> = IndexMap::new();
        let mut occurrences: IndexMap<i32, i32> = IndexMap::new();
        let mut reads: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut written: Option<i32> = None;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    written = Some(*id);
                    let prev = assigned_slots.get(id).copied().unwrap_or(true);
                    let is_slot = matches!(
                        &value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            is_slot_address: true,
                            ..
                        }
                    );
                    assigned_slots.insert(*id, prev && is_slot);
                }
                for root in SemanticExpressionWalk::roots(statement) {
                    for expression in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && Some(*id) != written
                        {
                            *occurrences.entry(*id).or_insert(0) += 1;
                        }
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &expression.kind
                            && name.as_ref() == "load.unknown"
                            && Self::is_zero_offset_read(arguments)
                            && !arguments.is_empty()
                            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                        {
                            *reads.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        assigned_slots
            .into_iter()
            .filter(|(id, all_slot)| {
                *all_slot
                    && !slots.contains_key(id)
                    && reads.get(id).copied().unwrap_or(0) > 0
                    && reads.get(id).copied().unwrap_or(0)
                        == occurrences.get(id).copied().unwrap_or(0)
            })
            .map(|(id, _)| id)
            .collect()
    }

    fn is_zero_offset_read(arguments: &[SemanticExpression]) -> bool {
        arguments.len() == 1
            || (arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]) == Some(0))
    }

    /// 同一个 usage 槽：名字（含落地的类型 / 方法名）与静态类型都相同。
    fn same_slot(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: lname,
                arguments: largs,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: rname,
                arguments: rargs,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        lname == rname
            && same_type(Self::type_key_of(&left.ty), Self::type_key_of(&right.ty))
            && largs.len() == rargs.len()
            && largs.iter().zip(rargs.iter()).all(|(a, b)| {
                matches!(
                    (AccessPathFacts::try_integer(a), AccessPathFacts::try_integer(b)),
                    (Some(x), Some(y)) if x == y
                )
            })
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<&TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.as_ref(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty),
            _ => None,
        }
    }

    /// 只赋过一次、值是两个槽地址之间的选择 `ssa.select(c, a, b)` 的局部。
    fn collect_slot_choices(
        method: &SemanticMethod,
        slots: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut assigned: IndexMap<i32, i32> = IndexMap::new();
        let mut choices: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assigned.entry(*id).or_insert(0) += 1;
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &value.kind
                        && name.as_ref() == "ssa.select"
                        && arguments.len() == 3
                        && Self::slot(&arguments[1], slots).is_some()
                        && Self::slot(&arguments[2], slots).is_some()
                    {
                        choices.insert(*id, value.clone());
                    }
                }
            }
        }
        for id in choices
            .keys()
            .copied()
            .filter(|id| assigned.get(id).copied().unwrap_or(0) != 1)
            .collect::<Vec<_>>()
        {
            choices.shift_remove(&id);
        }
        choices
    }

    fn slot(
        address: &SemanticExpression,
        slots: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        match &address.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                is_slot_address: true,
                ..
            } => Some(Arc::new(address.clone())),
            SemanticExpressionKind::Local { id, .. } => slots.get(id).cloned(),
            _ => None,
        }
    }

    fn deref(
        expression: Arc<SemanticExpression>,
        slots: &IndexMap<i32, Arc<SemanticExpression>>,
        choices: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "load.unknown"
            || arguments.is_empty()
            || arguments.len() > 2
            || (arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]) != Some(0))
        {
            return expression;
        }
        if let Some(slot) = Self::slot(&arguments[0], slots) {
            folded.set(folded.get() + 1);
            return Self::value(&slot, &expression);
        }
        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let Some(choice) = choices.get(id)
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: cname,
                arguments: cargs,
                access,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                ..
            } = &choice.kind
            && cargs.len() == 3
        {
            let first_slot = Self::slot(&cargs[1], slots);
            let second_slot = Self::slot(&cargs[2], slots);
            if let (Some(first_slot), Some(second_slot)) = (first_slot, second_slot) {
                folded.set(folded.get() + 1);
                let new_args: Arc<[SemanticExpression]> = Arc::from(vec![
                    cargs[0].clone(),
                    (*Self::value(&first_slot, &expression)).clone(),
                    (*Self::value(&second_slot, &expression)).clone(),
                ]);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: cname.clone(),
                        arguments: new_args,
                        access: access.clone(),
                        is_slot_address: false,
                        access_width: *access_width,
                        structure_return: structure_return.clone(),
                        calls_resolved_method: *calls_resolved_method,
                        float_registers: float_registers.clone(),
                        argument_registers: argument_registers.clone(),
                        usage_method: (*usage_method).clone(),
                        usage_field: usage_field.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: choice.evidence.union(&expression.evidence),
                });
            }
        }
        expression
    }

    /// 槽地址与槽值共用 adrp 页 + 位移两个输入；保留它们，和直接 adrp+ldr 降出来的值形一模一样。
    fn value(slot: &Arc<SemanticExpression>, load: &SemanticExpression) -> Arc<SemanticExpression> {
        let mut value = (**slot).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            is_slot_address, ..
        } = &mut value.kind
        {
            *is_slot_address = false;
        }
        value.evidence = slot.evidence.union(&load.evidence);
        Arc::new(value)
    }
}

// 避免 unused 警告的占位（IndexSet 在 C# 侧未用）。
#[allow(dead_code)]
type _Unused = IndexSet<i32>;
