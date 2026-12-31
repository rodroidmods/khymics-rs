//! Port of `Khymics.Decompiler/Semantics/FieldwiseValueCopyFolding.cs` (418 lines).
//!
//! 同一块里至少两个对应字段已经是 `dest.f = src.f` 时，
//! 其余对 `dest` 的 leftover 字段写补成 `src` 的同名字段。

use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct FieldwiseValueCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

const MIN_CORRESPONDING_FIELDS: usize = 2;

struct FieldWrite {
    index: usize,
    destination: SemanticExpression,
    target: SemanticExpression,
    target_key: FieldKey,
    target_ty: TypeConstraint,
    value: SemanticExpression,
    assign: SemanticStatement,
}

pub struct FieldwiseValueCopyFolding;

impl FieldwiseValueCopyFolding {
    pub fn apply(method: SemanticMethod) -> FieldwiseValueCopyFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let writes = Self::collect(block);
            if writes.is_empty() {
                continue;
            }

            let mut replacements: HashMap<usize, SemanticStatement> = HashMap::new();
            for group in writes.values() {
                // 同一个值类型的整颗值写进它自己的一个字段：只能是 V 的同一个字段。
                for write in group {
                    let TypeConstraint::ManagedValue { ty: whole, .. } = &write.value.ty else {
                        continue;
                    };
                    if matches!(write.target_ty, TypeConstraint::ManagedValue { .. }) {
                        continue;
                    }
                    let SemanticExpressionKind::Local { id: value_id, .. } = &write.value.kind
                    else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id: dest_id, .. } = &write.destination.kind
                    else {
                        continue;
                    };
                    if value_id == dest_id {
                        continue;
                    }
                    let Some(container) = Self::try_owner(&write.destination, &write.target) else {
                        continue;
                    };
                    if !TypeKey::same_definition(whole, &container) {
                        continue;
                    }
                    let new_value = SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: write.target_key.clone(),
                            receiver: Some(Arc::new(write.value.clone())),
                            is_static: false,
                        },
                        write.target_ty.clone(),
                        write.assign.evidence.clone(),
                    );
                    replacements.insert(write.index, Self::with_value(&write.assign, new_value));
                    folded += 1;
                }

                let Some((source, owner, read)) =
                    Self::try_dominant_source(group, &definitions, block)
                else {
                    continue;
                };

                let pending: Vec<usize> = group
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| !replacements.contains_key(&w.index))
                    .map(|(i, _)| i)
                    .collect();
                for pending_index in pending {
                    let write = &group[pending_index];
                    // 源在锚点之后、这次写之前被改写过，在这里重读就错了，不补。
                    if !Self::is_leftover_value(
                        &write.value,
                        &write.target_ty,
                        &owner,
                        &definitions,
                    ) || Self::mutated_between(block, &source, read, write.index as i32)
                    {
                        continue;
                    }
                    let new_value = SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: write.target_key.clone(),
                            receiver: Some(Arc::new(source.clone())),
                            is_static: false,
                        },
                        write.target_ty.clone(),
                        write.assign.evidence.clone(),
                    );
                    replacements.insert(write.index, Self::with_value(&write.assign, new_value));
                    folded += 1;
                }
            }

            if replacements.is_empty() {
                continue;
            }
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .map(|(index, statement)| {
                    replacements
                        .get(&index)
                        .cloned()
                        .unwrap_or_else(|| statement.clone())
                })
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            FieldwiseValueCopyFoldingResult { method, folded: 0 }
        } else {
            FieldwiseValueCopyFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn with_value(assign: &SemanticStatement, value: SemanticExpression) -> SemanticStatement {
        match &assign.kind {
            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(value),
                },
                evidence: assign.evidence.clone(),
            },
            _ => assign.clone(),
        }
    }

    fn collect(block: &SemanticBlock) -> IndexMap<i32, Vec<FieldWrite>> {
        let mut writes: IndexMap<i32, Vec<FieldWrite>> = IndexMap::new();
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &target.kind
            else {
                continue;
            };
            if !matches!(receiver.kind, SemanticExpressionKind::Local { .. }) {
                continue;
            }
            if Self::try_owner(receiver, target).is_none() {
                continue;
            }
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                continue;
            };
            writes.entry(*id).or_default().push(FieldWrite {
                index,
                destination: (**receiver).clone(),
                target: (**target).clone(),
                target_key: key.clone(),
                target_ty: target.ty.clone(),
                value: (**value).clone(),
                assign: statement.clone(),
            });
        }
        writes
    }

    /// 锚点最多的源；`read` 是最后一个锚点读源的位置。
    fn try_dominant_source(
        writes: &[FieldWrite],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        block: &SemanticBlock,
    ) -> Option<(SemanticExpression, TypeKey, i32)> {
        // id -> (local expr, owner, reads)
        let mut counts: IndexMap<i32, (SemanticExpression, TypeKey, Vec<i32>)> = IndexMap::new();
        for write in writes {
            let Some((receiver, write_owner)) = Self::try_corresponding_source(write, definitions)
            else {
                continue;
            };
            let Some(point) = Self::read_point(block, write) else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                continue;
            };
            match counts.get_mut(id) {
                Some((_, _, reads)) => reads.push(point),
                None => {
                    counts.insert(*id, (receiver, write_owner, vec![point]));
                }
            }
        }

        let mut best = 0usize;
        let mut result: Option<(SemanticExpression, TypeKey, i32)> = None;
        for (local, owner, reads) in counts.values() {
            if reads.len() < MIN_CORRESPONDING_FIELDS || reads.len() <= best {
                continue;
            }
            let min = *reads.iter().min().unwrap();
            let max = *reads.iter().max().unwrap();
            if Self::mutated_between(block, local, min, max) {
                continue;
            }
            best = reads.len();
            result = Some((local.clone(), owner.clone(), max));
        }
        if best >= MIN_CORRESPONDING_FIELDS {
            result
        } else {
            None
        }
    }

    /// 这次写的值在本块里哪一处读的源：顺着本块里的单次赋值往回找；找不到为 None。
    fn read_point(block: &SemanticBlock, write: &FieldWrite) -> Option<i32> {
        let mut point = write.index as i32;
        let mut current = write.value.clone();
        for _depth in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let local_id = *id;
            let mut defined = -1;
            for index in (0..point).rev() {
                if let SemanticStatementKind::Assign { target, value } =
                    &block.statements[index as usize].kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    defined = index;
                    current = (**value).clone();
                    break;
                }
            }
            if defined < 0 {
                return None;
            }
            point = defined;
        }
        if matches!(current.kind, SemanticExpressionKind::Field { .. }) {
            Some(point)
        } else {
            None
        }
    }

    /// (from, to) 之间有没有改写 `source` 的语句。
    fn mutated_between(
        block: &SemanticBlock,
        source: &SemanticExpression,
        from: i32,
        to: i32,
    ) -> bool {
        let SemanticExpressionKind::Local { id: source_id, .. } = &source.kind else {
            return false;
        };
        let lo = from.min(to) + 1;
        let hi = to.max(from);
        for index in lo..hi {
            let statement = &block.statements[index as usize];
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                let mut root: &SemanticExpression = target;
                while let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &root.kind
                {
                    root = receiver;
                }
                if matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if id == source_id)
                {
                    return true;
                }
            }
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && arguments.iter().any(|argument| {
                    SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                        .iter()
                        .any(|node| {
                            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if id == source_id)
                        })
                })
            {
                return true;
            }
            let clobbered = SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } => {
                        (matches!(receiver.as_deref().map(|r| &r.kind), Some(SemanticExpressionKind::Local { id, .. }) if id == source_id))
                            || arguments.iter().any(|argument| {
                                matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if id == source_id)
                            })
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if name.starts_with("call.") =>
                    {
                        arguments.iter().any(|argument| {
                            matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if id == source_id)
                        })
                    }
                    _ => false,
                });
            if clobbered {
                return true;
            }
        }
        false
    }

    fn try_corresponding_source(
        write: &FieldWrite,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, TypeKey)> {
        let derefed = SemanticDefinitions::deref(&Arc::new(write.value.clone()), definitions);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &derefed.kind
        else {
            return None;
        };
        if !Self::same_field(&write.target_key, key) {
            return None;
        }
        let source = Self::try_local_receiver(receiver, definitions)?;
        let SemanticExpressionKind::Local { id: source_id, .. } = &source.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: dest_id, .. } = &write.destination.kind else {
            return None;
        };
        if source_id == dest_id {
            return None;
        }
        let owner = Self::try_owner(&source, &write.target)?;
        let dest_owner = Self::try_owner(&write.destination, &write.target)?;
        if !TypeKey::same_definition(&owner, &dest_owner) {
            return None;
        }
        Some((source, owner))
    }

    fn try_local_receiver(
        receiver: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let derefed = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        if matches!(derefed.kind, SemanticExpressionKind::Local { .. }) {
            return Some((*derefed).clone());
        }
        if matches!(receiver.kind, SemanticExpressionKind::Local { .. }) {
            return Some(receiver.clone());
        }
        None
    }

    fn try_owner(destination: &SemanticExpression, field: &SemanticExpression) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty, .. } = &destination.ty
            && !ty.name.is_empty()
        {
            return Some(ty.clone());
        }
        if let SemanticExpressionKind::Field { key, .. } = &field.kind
            && !key.declaring_type.name.is_empty()
        {
            return Some(key.declaring_type.clone());
        }
        None
    }

    fn same_field(left: &FieldKey, right: &FieldKey) -> bool {
        left.name == right.name
            && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
    }

    fn is_leftover_value(
        value: &SemanticExpression,
        dest_field_type: &TypeConstraint,
        owner: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::is_direct_leftover(value, dest_field_type, owner) {
            return true;
        }
        let deref = SemanticDefinitions::deref(&Arc::new(value.clone()), definitions);
        !matches!(
            deref.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Constant { .. }
        ) && Self::is_direct_leftover(&deref, dest_field_type, owner)
    }

    fn is_direct_leftover(
        value: &SemanticExpression,
        dest_field_type: &TypeConstraint,
        owner: &TypeKey,
    ) -> bool {
        if let SemanticExpressionKind::Unary { operand, .. } = &value.kind {
            return Self::is_direct_leftover(operand, dest_field_type, owner);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            && Self::is_leftover_intrinsic(name)
        {
            return true;
        }
        if !Self::is_scalar_field(dest_field_type) {
            return false;
        }
        match &value.ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::Unknown { .. } => true,
            TypeConstraint::ManagedValue { ty: whole, .. } => {
                TypeKey::same_definition(whole, owner)
            }
            _ => false,
        }
    }

    fn is_scalar_field(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Unknown { .. }
        )
    }

    fn is_leftover_intrinsic(name: &str) -> bool {
        matches!(
            name,
            "load.unknown"
                | "load.compound"
                | "load.compound_part"
                | "insert.compound_part"
                | "insert.register_lane"
                | "FromPointer"
                | "ToPointer"
        )
    }
}
