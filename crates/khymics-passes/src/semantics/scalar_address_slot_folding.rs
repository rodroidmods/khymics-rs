//! Port of `Khymics.Decompiler/Semantics/ScalarAddressSlotFolding.cs` (1107 lines).
//!
//! NOTE(port): 全量移植完成——`Apply`（:29）、`RewriteUnboundFirstFieldLoads` /
//! `TryUniqueFirstFieldRead` / `ValueLocalAliases` / `ValueExpressions` /
//! `IsUnboundScalarCompoundLoad` / `RewriteNumericUses` ×2、
//! `InferSlots` / `DropUnrewrittenPointerReads` / `DropInteriorPointers` /
//! `DropOutOfBoundsBases` / `InferHomogeneousSpillSlots` /
//! `TryHomogeneousSlotType` / `IsTwoFloatAggregate`、
//! `RewriteStatement` / `RewriteLoad` / `OwnerOf` /
//! `TryWholeValueFromFirstField` / `UnwrapNumericConvert` /
//! `IsFirstFieldOfValueType` / `IsScalarAddressType` /
//! `TryStoreDestination` / `TryStoreDestinationIndex` / `NextLocalId`。
//! C# 里两处 `parts as IInstanceFieldLookup`（量体积）经
//! `IValueTypePartLookup::instance_fields_lookup` 借用面取得同一对象，等效于 C# 下转。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, IValueTypePartLookup};
/// C# `record ScalarAddressSlotFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct ScalarAddressSlotFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ScalarAddressSlotFolding;

/// C# 的 WellKnownVector2（:26）。
fn well_known_vector2() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector2")
}

impl ScalarAddressSlotFolding {
    /// C# `Apply` (:29)。
    pub fn apply(
        method: SemanticMethod,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> ScalarAddressSlotFoldingResult {
        let Some(parts) = parts else {
            return ScalarAddressSlotFoldingResult { method, folded: 0 };
        };

        let context = method.method.declaring_type.clone();
        let slots = Self::infer_slots(&method, parts, &context);
        if slots.is_empty() {
            return Self::rewrite_unbound_first_field_loads(method, parts, &context);
        }

        let mut next_id = Self::next_local_id(&method);
        let mut replacements: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, ty) in &slots {
            replacements.insert(
                *id,
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: next_id,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: TypeConstraint::ManagedValue {
                        ty: ty.clone(),
                        evidence: EvidenceSet::empty(),
                    },
                    evidence: EvidenceSet::empty(),
                }),
            );
            next_id += 1;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let mapped =
                    Self::rewrite_statement(statement, &replacements, parts, &context, &mut folded);
                changed |= mapped != *statement;
                statements.push(mapped);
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

        let slotted = if rewritten.is_empty() {
            ScalarAddressSlotFoldingResult { method, folded: 0 }
        } else {
            ScalarAddressSlotFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        };
        let slotted_folded = slotted.folded;
        let lost = Self::rewrite_unbound_first_field_loads(slotted.method, parts, &context);
        if lost.folded == 0 {
            ScalarAddressSlotFoldingResult {
                method: lost.method,
                folded: slotted_folded,
            }
        } else {
            ScalarAddressSlotFoldingResult {
                method: lost.method,
                folded: slotted_folded + lost.folded,
            }
        }
    }

    /// C# `RewriteUnboundFirstFieldLoads` (:96)。
    fn rewrite_unbound_first_field_loads(
        method: SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> ScalarAddressSlotFoldingResult {
        let Some(field) = Self::try_unique_first_field_read(&method, parts, context) else {
            return ScalarAddressSlotFoldingResult { method, folded: 0 };
        };

        let defined = Self::assigned_locals(&method);
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let mapped = Self::rewrite_numeric_uses_statement(statement, &|expression| {
                    if !Self::is_unbound_scalar_compound_load(&expression, &defined) {
                        return expression;
                    }

                    folded.set(folded.get() + 1);
                    let mut next = (*field).clone();
                    next.evidence = expression.evidence.union(&field.evidence);
                    Arc::new(next)
                });
                changed |= mapped != *statement;
                statements.push(mapped);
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

        if rewritten.is_empty() {
            ScalarAddressSlotFoldingResult { method, folded: 0 }
        } else {
            ScalarAddressSlotFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    /// C# `AssignedLocals` (:145)。
    fn assigned_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut defined: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                defined.insert(*id);
            }
        }

        defined
    }

    /// C# `TryUniqueFirstFieldRead` (:162)。
    fn try_unique_first_field_read(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut aliases = Self::value_local_aliases(method);
        let mut reads: HashMap<String, (Arc<SemanticExpression>, HashSet<String>)> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in Self::value_expressions(statement) {
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } = &expression.kind
                else {
                    continue;
                };
                if !matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    || !Self::try_receiver_identity(receiver, &mut aliases).is_some_and(|found| {
                        let entry = reads
                            .entry(found)
                            .or_insert_with(|| (receiver.clone(), HashSet::new()));
                        entry.1.insert(key.name.to_string());
                        true
                    })
                {
                    continue;
                }
            }
        }

        let mut unique: Option<Arc<SemanticExpression>> = None;
        for (receiver, names) in reads.values() {
            let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
                continue;
            };
            if names.len() < 2 {
                continue;
            }
            let Some(first) = parts.find_instance_field_by_layout_index(owner, 0, Some(context))
            else {
                continue;
            };
            if !matches!(first.ty, TypeConstraint::Float { .. }) {
                continue;
            }

            let candidate = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: receiver.evidence.clone(),
            });
            if unique.is_some() {
                return None;
            }

            unique = Some(candidate);
        }

        unique
    }

    /// C# `ValueLocalAliases` (:226)。
    fn value_local_aliases(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut parent: HashMap<i32, i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: dest, .. } = &target.kind else {
                continue;
            };
            if !matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
                continue;
            }
            let SemanticExpressionKind::Local { id: source, .. } = &value.kind else {
                continue;
            };
            if !matches!(value.ty, TypeConstraint::ManagedValue { .. }) {
                continue;
            }

            parent.entry(*dest).or_insert(*dest);
            parent.entry(*source).or_insert(*source);
            let dest_root = Self::find_alias(&mut parent, *dest);
            let source_root = Self::find_alias(&mut parent, *source);
            parent.insert(dest_root, source_root);
        }

        parent
    }

    /// C# `FindAlias` (:256)。
    fn find_alias(parent: &mut HashMap<i32, i32>, id: i32) -> i32 {
        let Some(&next) = parent.get(&id) else {
            return id;
        };
        if next == id {
            return id;
        }

        let root = Self::find_alias(parent, next);
        parent.insert(id, root);
        root
    }

    /// C# `ValueExpressions` (:266)。
    fn value_expressions(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => SemanticExpressionWalk::all(Some(value)),
            SemanticStatementKind::Return {
                value: Some(returned),
                ..
            } => SemanticExpressionWalk::all(Some(returned)),
            SemanticStatementKind::Expression { value } => SemanticExpressionWalk::all(Some(value)),
            SemanticStatementKind::StoreIntrinsic { arguments, .. } if !arguments.is_empty() => {
                let first = Arc::new(arguments[0].clone());
                SemanticExpressionWalk::all(Some(&first))
            }
            _ => Vec::new(),
        }
    }

    /// C# `TryReceiverIdentity` (:277)。
    fn try_receiver_identity(
        receiver: &SemanticExpression,
        aliases: &mut HashMap<i32, i32>,
    ) -> Option<String> {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => {
                Some(format!("L{}", Self::find_alias(aliases, *id)))
            }
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
            _ => None,
        }
    }

    /// C# `IsUnboundScalarCompoundLoad` (:296)。
    fn is_unbound_scalar_compound_load(
        expression: &SemanticExpression,
        defined: &HashSet<i32>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return false;
        }
        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return false;
        };
        Self::is_scalar_address_type(&arguments[0].ty)
            && !defined.contains(id)
            && matches!(
                expression.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Unknown { .. }
            )
            && (arguments.len() < 2 || SemanticConstants::try_int64(&arguments[1]) == Some(0))
    }

    /// C# `RewriteNumericUses`（语句重载，:309）。
    fn rewrite_numeric_uses_statement(
        statement: &SemanticStatement,
        fold: &dyn Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_numeric_uses(value.clone(), fold),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return {
                value: Some(returned),
            } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_numeric_uses(returned.clone(), fold)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_numeric_uses(value.clone(), fold),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    /// C# `RewriteNumericUses`（表达式重载，:326）。
    fn rewrite_numeric_uses(
        expression: Arc<SemanticExpression>,
        fold: &dyn Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut next.kind
                {
                    *l = fold(Self::rewrite_numeric_uses(left.clone(), fold));
                    *r = fold(Self::rewrite_numeric_uses(right.clone(), fold));
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Unary { operand: o, .. } = &mut next.kind {
                    *o = fold(Self::rewrite_numeric_uses(operand.clone(), fold));
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let next_receiver = receiver
                    .as_ref()
                    .map(|value| fold(Self::rewrite_numeric_uses(value.clone(), fold)));
                let next_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|argument| {
                        (*fold(Self::rewrite_numeric_uses(Arc::new(argument.clone()), fold)))
                            .clone()
                    })
                    .collect();
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: recv,
                    arguments: args,
                    ..
                } = &mut next.kind
                {
                    *recv = next_receiver;
                    *args = Arc::from(next_arguments);
                }
                Arc::new(next)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "FromPointer" | "ToPointer" | "ptr.from" | "ptr.to"
                ) =>
            {
                expression
            }
            _ => fold(expression),
        }
    }

    /// C# `InferSlots` (:361)。
    fn infer_slots(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> HashMap<i32, TypeKey> {
        let mut found: HashMap<i32, TypeKey> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
                continue;
            };
            let Some((destination, offset)) = Self::try_store_destination(statement) else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &destination.kind else {
                continue;
            };
            if !Self::is_scalar_address_type(&destination.ty)
                || offset != 0
                || !Self::is_first_field_of_value_type(&arguments[0], parts, context).is_some_and(
                    |owner| {
                        if rejected.contains(id) {
                            return false;
                        }
                        if let Some(existing) = found.get(id)
                            && !TypeKey::same_definition(existing, &owner)
                        {
                            found.remove(id);
                            rejected.insert(*id);
                            return false;
                        }
                        found.insert(*id, owner);
                        true
                    },
                )
            {
                continue;
            }
        }

        Self::infer_homogeneous_spill_slots(method, parts, context, &mut found, &rejected);
        Self::drop_interior_pointers(method, &mut found);
        // C# `parts as IInstanceFieldLookup`。
        let sizes = parts
            .instance_fields_lookup()
            .map(|lookup| lookup as &dyn IInstanceFieldLookup);
        Self::drop_out_of_bounds_bases(method, sizes, context, &mut found);
        Self::drop_unrewritten_pointer_reads(method, sizes, context, &mut found);
        found
    }

    /// C# `DropUnrewrittenPointerReads` (:408)。
    fn drop_unrewritten_pointer_reads(
        method: &SemanticMethod,
        sizes: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        found: &mut HashMap<i32, TypeKey>,
    ) {
        if found.is_empty() {
            return;
        }

        // 浮点标量被 SSA 与结构体槽并到同一号时，原来的浮点算术属于标量本身，照旧保留。
        let mut pointer_candidates: HashMap<i32, (TypeKey, Option<i32>)> = HashMap::new();
        let mut float_locals: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && found.contains_key(id)
                    && matches!(node.ty, TypeConstraint::Float { .. })
                {
                    float_locals.insert(*id);
                }
            }
        }

        for (id, owner) in found.iter() {
            if !float_locals.contains(id) {
                pointer_candidates.insert(
                    *id,
                    (
                        owner.clone(),
                        sizes.and_then(|s| s.unboxed_instance_size(owner, Some(context))),
                    ),
                );
            }
        }

        if pointer_candidates.is_empty() {
            return;
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && let Some(dest_index) = Self::try_store_destination_index(statement)
            {
                let has_const_offset = Self::try_store_destination(statement).is_some();
                for (index, argument) in arguments.iter().enumerate() {
                    if index == dest_index as usize
                        && has_const_offset
                        && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && pointer_candidates.contains_key(id)
                    {
                        continue;
                    }

                    Self::scan_expression(argument, found, &mut pointer_candidates);
                }

                continue;
            }

            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Self::scan_expression(target, found, &mut pointer_candidates);
                }

                Self::scan_expression(value, found, &mut pointer_candidates);
                continue;
            }

            for root in SemanticExpressionWalk::roots(statement) {
                Self::scan_expression(&root, found, &mut pointer_candidates);
            }
        }
    }

    /// C# `DropUnrewrittenPointerReads` 里的本地 `ScanExpression` (:485)。
    fn scan_expression(
        expression: &SemanticExpression,
        found: &mut HashMap<i32, TypeKey>,
        pointer_candidates: &mut HashMap<i32, (TypeKey, Option<i32>)>,
    ) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && pointer_candidates.contains_key(id)
        {
            found.remove(id);
            pointer_candidates.remove(id);
            return;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            // C# 的 load.compound_part 特例：lane 0..=7 的读可改写，不算未改写读。
            if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && pointer_candidates.contains_key(id)
                && let Some(part_index) = SemanticConstants::try_int64(&arguments[1])
                && (0..=7).contains(&part_index)
            {
                return;
            }

            if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty()
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && pointer_candidates.contains_key(id)
                && (arguments.len() < 2 || SemanticConstants::try_int64(&arguments[1]).is_some())
            {
                return;
            }
        }

        if let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &expression.kind
        {
            if let Some(receiver) = receiver {
                let skip = matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if pointer_candidates.get(id).is_some_and(|info| Self::can_rewrite_receiver(expression, &info.0)));
                if !skip {
                    Self::scan_expression(receiver, found, pointer_candidates);
                }
            }

            for (index, argument) in arguments.iter().enumerate() {
                let skip = matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if pointer_candidates.get(id).is_some_and(|info| Self::can_rewrite_argument(expression, index, &info.0)));
                if skip {
                    continue;
                }

                Self::scan_expression(argument, found, pointer_candidates);
            }

            return;
        }

        // alloca 链上以本槽地址加减常量算相邻槽地址（偏移落在 [0, sizeof) 之外）不别名本槽内容。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+" | "-")
            && let SemanticExpressionKind::Local { id, .. } = &left.kind
            && let Some(info) = pointer_candidates.get(id)
            && let Some(delta) = SemanticConstants::try_int64(right)
        {
            let offset = if operator.as_ref() == "-" {
                -delta
            } else {
                delta
            };
            if Self::is_disjoint_slot_offset(offset, info.1) {
                return;
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "+"
            && let SemanticExpressionKind::Local { id, .. } = &right.kind
            && let Some(info) = pointer_candidates.get(id)
            && let Some(delta) = SemanticConstants::try_int64(left)
            && Self::is_disjoint_slot_offset(delta, info.1)
        {
            return;
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::scan_expression(&child, found, pointer_candidates);
        }
    }

    /// C# `IsDisjointSlotOffset` (:556)。
    fn is_disjoint_slot_offset(offset: i64, size: Option<i32>) -> bool {
        offset < 0 || size.is_some_and(|bytes| bytes > 0 && offset >= bytes as i64)
    }

    /// C# `CanRewriteReceiver` (:559)。
    fn can_rewrite_receiver(call: &SemanticExpression, owner: &TypeKey) -> bool {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };
        method
            .as_ref()
            .is_some_and(|m| TypeKey::same_definition(&m.declaring_type, owner))
    }

    /// C# `CanRewriteArgument` (:563)。
    fn can_rewrite_argument(call: &SemanticExpression, index: usize, owner: &TypeKey) -> bool {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return false;
        };
        if index >= parameter_types.len() {
            return false;
        }

        match &parameter_types[index] {
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } => TypeKey::same_definition(by_ref, owner),
            TypeConstraint::ManagedValue { ty, .. } => TypeKey::same_definition(ty, owner),
            _ => false,
        }
    }

    /// C# `DropInteriorPointers` (:584)。
    fn drop_interior_pointers(method: &SemanticMethod, found: &mut HashMap<i32, TypeKey>) {
        if found.is_empty() {
            return;
        }

        let mut assigned: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                assigned.entry(*id).or_default().push(value.clone());
            }
        }
        for id in found.keys().copied().collect::<Vec<_>>() {
            if Self::is_interior(id, 0, &assigned) {
                found.remove(&id);
            }
        }
    }

    /// C# `DropInteriorPointers` 里的本地 `Interior` (:605)。
    fn is_interior(
        id: i32,
        depth: i32,
        assigned: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
    ) -> bool {
        depth < 4
            && assigned.get(&id).is_some_and(|values| {
                values.iter().any(|value| match &value.kind {
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if matches!(operator.as_ref(), "+" | "-") => {
                        Self::is_reference(&left.ty) || Self::is_reference(&right.ty)
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "ptr.add" | "ptr.subtract") =>
                    {
                        true
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(
                            name.as_ref(),
                            "arm64.store_writeback" | "arm64.address_writeback"
                        ) && matches!(arguments.first(), Some(first) if matches!(first.kind, SemanticExpressionKind::Local { .. })) =>
                    {
                        match &arguments[0].kind {
                            SemanticExpressionKind::Local { id: source, .. } => {
                                *source != id && Self::is_interior(*source, depth + 1, assigned)
                            }
                            _ => false,
                        }
                    }
                    SemanticExpressionKind::Local { id: source, .. } => {
                        *source != id && Self::is_interior(*source, depth + 1, assigned)
                    }
                    _ => false,
                })
            })
    }

    /// C# `IsReference` (:619)。
    fn is_reference(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
        )
    }

    /// C# `DropOutOfBoundsBases` (:627)。
    fn drop_out_of_bounds_bases(
        method: &SemanticMethod,
        sizes: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        found: &mut HashMap<i32, TypeKey>,
    ) {
        if sizes.is_none() || found.is_empty() {
            return;
        }
        let sizes = sizes.expect("checked above");

        let definitions = SemanticDefinitions::collect(method);
        let mut frame_bases: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && found.contains_key(id)
                    && definitions.contains_key(id)
                    && FramePointerAddressFolding::try_frame_offset(&node, &definitions).is_some()
                {
                    frame_bases.insert(*id);
                }
            }
        }
        let mut limits: HashMap<i32, Option<i32>> = found
            .iter()
            .filter(|(id, _)| frame_bases.contains(id))
            .map(|(id, owner)| (*id, sizes.unboxed_instance_size(owner, Some(context))))
            .collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                    && let Some((destination, offset)) = Self::try_store_destination(statement)
                    && let SemanticExpressionKind::Local { id, .. } = &destination.kind
                {
                    Self::check_out_of_bounds(*id, offset, &mut limits, found);
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                        && let Some(at) = SemanticConstants::try_int64(&arguments[1])
                    {
                        Self::check_out_of_bounds(*id, at, &mut limits, found);
                    }
                }
            }
        }
    }

    /// C# `DropOutOfBoundsBases` 里的本地 `Check` (:677)。
    fn check_out_of_bounds(
        id: i32,
        offset: i64,
        limits: &mut HashMap<i32, Option<i32>>,
        found: &mut HashMap<i32, TypeKey>,
    ) {
        if let Some(Some(bytes)) = limits.get(&id)
            && (offset < 0 || offset >= i64::from(*bytes))
        {
            found.remove(&id);
            limits.remove(&id);
        }
    }

    /// C# `InferHomogeneousSpillSlots` (:693)。
    fn infer_homogeneous_spill_slots(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
        found: &mut HashMap<i32, TypeKey>,
        rejected: &HashSet<i32>,
    ) {
        let mut stored: HashSet<i32> = HashSet::new();
        let mut loaded: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(
                        name.as_ref(),
                        "load.unknown" | "load.compound" | "load.compound_part"
                    )
                    && !arguments.is_empty()
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    && Self::is_scalar_address_type(&arguments[0].ty)
                {
                    loaded.insert(*id);
                }
            }
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
                continue;
            };
            let Some((destination, offset)) = Self::try_store_destination(statement) else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &destination.kind else {
                continue;
            };
            if Self::is_scalar_address_type(&destination.ty)
                && offset == 0
                && !arguments.is_empty()
                && Self::is_float_lane(&arguments[0])
            {
                stored.insert(*id);
            }
        }

        for id in stored {
            if !loaded.contains(&id) || rejected.contains(&id) || found.contains_key(&id) {
                continue;
            }

            if let Some(owner) = Self::try_homogeneous_slot_type(method, parts, context) {
                found.insert(id, owner);
            }
        }
    }

    /// C# `IsFloatLane` (:746)。
    fn is_float_lane(value: &SemanticExpression) -> bool {
        matches!(value.ty, TypeConstraint::Float { .. })
            || matches!(
                &value.kind,
                SemanticExpressionKind::Constant { value, .. }
                    if matches!(value, ConstValue::F32(_) | ConstValue::F64(_))
            )
    }

    /// C# `TryHomogeneousSlotType` (:750)。
    fn try_homogeneous_slot_type(
        method: &SemanticMethod,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let TypeConstraint::ManagedValue { ty, .. } = &expression.ty
                    && matches!(expression.kind, SemanticExpressionKind::Local { .. })
                    && Self::is_two_float_aggregate(ty, parts, context)
                {
                    return Some(ty.clone());
                }
            }
        }

        if Self::is_two_float_aggregate(&well_known_vector2(), parts, context) {
            return Some(well_known_vector2());
        }

        None
    }

    /// C# `IsTwoFloatAggregate` (:782)。
    fn is_two_float_aggregate(
        owner: &TypeKey,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> bool {
        parts
            .find_instance_field_by_layout_index(owner, 0, Some(context))
            .is_some_and(|first| matches!(first.ty, TypeConstraint::Float { .. }))
            && parts
                .find_instance_field_by_layout_index(owner, 1, Some(context))
                .is_some_and(|second| matches!(second.ty, TypeConstraint::Float { .. }))
            && parts
                .find_instance_field_by_layout_index(owner, 2, Some(context))
                .is_none()
    }

    /// C# `RewriteStatement` (:790)。
    fn rewrite_statement(
        statement: &SemanticStatement,
        replacements: &HashMap<i32, Arc<SemanticExpression>>,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
        folded: &mut i32,
    ) -> SemanticStatement {
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
            && let Some(dest_index) = Self::try_store_destination_index(statement)
            && let Some((_, store_offset)) = Self::try_store_destination(statement)
        {
            let mut next_arguments: Vec<SemanticExpression> = arguments.to_vec();
            let mut changed = false;
            let mut dest_slot: Option<Arc<SemanticExpression>> = None;
            for index in 0..arguments.len() {
                let argument_arc = Arc::new(arguments[index].clone());
                let next: Arc<SemanticExpression> = if index == dest_index as usize
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                    && let Some(slot) = replacements.get(id)
                {
                    dest_slot = Some(slot.clone());
                    slot.clone()
                } else {
                    let count = Cell::new(*folded);
                    let rewritten = SemanticExpressionRewrite::expression(
                        argument_arc.clone(),
                        &|expression| {
                            let mut inner = count.get();
                            let result = Self::rewrite_load(
                                expression,
                                replacements,
                                parts,
                                context,
                                &mut inner,
                            );
                            count.set(inner);
                            result
                        },
                        false,
                    );
                    *folded = count.get();
                    rewritten
                };

                if !Arc::ptr_eq(&next, &argument_arc) {
                    next_arguments[index] = (*next).clone();
                    changed = true;
                    *folded += 1;
                }
            }

            if let Some(typed) = &dest_slot
                && store_offset == 0
                && !next_arguments.is_empty()
                && let Some(whole) = Self::try_whole_value_from_first_field(
                    &next_arguments[0],
                    typed,
                    parts,
                    context,
                )
            {
                *folded += 1;
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: typed.clone(),
                        value: whole,
                    },
                    evidence: statement.evidence.clone(),
                };
            }

            return if changed {
                SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(next_arguments),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                }
            } else {
                statement.clone()
            };
        }

        let mapped_count = Cell::new(*folded);
        let mapped = SemanticExpressionMap::map_statement(statement, &|expression| {
            let mut inner = mapped_count.get();
            let result = Self::rewrite_load(expression, replacements, parts, context, &mut inner);
            mapped_count.set(inner);
            result
        });
        *folded = mapped_count.get();
        mapped
    }

    /// C# `RewriteLoad` (:850)。
    fn rewrite_load(
        expression: Arc<SemanticExpression>,
        replacements: &HashMap<i32, Arc<SemanticExpression>>,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &expression.kind
        {
            let mut next_receiver = receiver.clone();
            let mut changed = false;
            if let Some(receiver) = receiver
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && let Some(receiver_slot) = replacements.get(id)
                && Self::can_rewrite_receiver(&expression, &Self::owner_of(receiver_slot))
            {
                next_receiver = Some(receiver_slot.clone());
                changed = true;
                *folded += 1;
            }

            let mut next_arguments: Vec<SemanticExpression> = arguments.to_vec();
            for (index, argument) in arguments.iter().enumerate() {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                    && let Some(arg_slot) = replacements.get(id)
                    && Self::can_rewrite_argument(&expression, index, &Self::owner_of(arg_slot))
                {
                    next_arguments[index] = (**arg_slot).clone();
                    changed = true;
                    *folded += 1;
                }
            }

            if !changed {
                return expression;
            }

            let mut next_expression = (*expression).clone();
            if let SemanticExpressionKind::Call {
                receiver: recv,
                arguments: args,
                ..
            } = &mut next_expression.kind
            {
                *recv = next_receiver;
                *args = Arc::from(next_arguments);
            }
            return Arc::new(next_expression);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let Some(part_slot) = replacements.get(id)
            && let Some(part_index) = SemanticConstants::try_int64(&arguments[1])
            && (0..=7).contains(&part_index)
            && let Some(part) = parts.find_instance_field_by_layout_index(
                &Self::owner_of(part_slot),
                part_index as i32,
                Some(context),
            )
        {
            *folded += 1;
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: part.key.clone(),
                    receiver: Some(part_slot.clone()),
                    is_static: false,
                },
                ty: part.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || arguments.is_empty()
            || !matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if replacements.contains_key(id))
        {
            return expression;
        }
        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return expression;
        };
        let Some(slot) = replacements.get(id) else {
            return expression;
        };

        let offset = if arguments.len() >= 2 {
            let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
                return expression;
            };
            offset
        } else {
            0
        };

        *folded += 1;
        if offset == 0
            && matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 32)
        {
            return parts
                .find_instance_field_by_layout_index(&Self::owner_of(slot), 0, Some(context))
                .map(|first| {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: first.key.clone(),
                            receiver: Some(slot.clone()),
                            is_static: false,
                        },
                        ty: first.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                })
                .unwrap_or_else(|| slot.clone());
        }

        if offset == 0 {
            return slot.clone();
        }

        let mut next = (*expression).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args, ..
        } = &mut next.kind
        {
            let mut next_arguments: Vec<SemanticExpression> = args.to_vec();
            next_arguments[0] = (**slot).clone();
            *args = Arc::from(next_arguments);
        }
        Arc::new(next)
    }

    /// C# `OwnerOf` (:942)。
    fn owner_of(slot: &SemanticExpression) -> TypeKey {
        match &slot.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => TypeKey::new("", "", ""),
        }
    }

    /// C# `TryWholeValueFromFirstField` (:951)。
    fn try_whole_value_from_first_field(
        value: &SemanticExpression,
        slot: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let owner = Self::is_first_field_of_value_type(value, parts, context)?;
        let TypeConstraint::ManagedValue { ty: slot_type, .. } = &slot.ty else {
            return None;
        };
        if !TypeKey::same_definition(&owner, slot_type) {
            return None;
        }
        let unwrapped = Self::unwrap_numeric_convert(value);
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &unwrapped.kind
        else {
            return None;
        };

        if matches!(receiver.kind, SemanticExpressionKind::NewObject { .. })
            || Self::is_two_float_aggregate(&owner, parts, context)
        {
            return Some(receiver.clone());
        }

        None
    }

    /// C# `UnwrapNumericConvert` (:977)。
    fn unwrap_numeric_convert(value: &SemanticExpression) -> SemanticExpression {
        let mut current = value.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "float_convert"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                            | "sign_extend"
                            | "zero_extend"
                            | "truncate"
                            | "abi.return_cast"
                    ) =>
                {
                    current = (**operand).clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "float_convert" | "int_convert" | "uint_convert" | "cast"
                ) && !arguments.is_empty() =>
                {
                    current = arguments[0].clone();
                }
                _ => return current,
            }
        }
    }

    /// C# `IsFirstFieldOfValueType` (:1004)。
    fn is_first_field_of_value_type(
        value: &SemanticExpression,
        parts: &dyn IValueTypePartLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        let unwrapped = Self::unwrap_numeric_convert(value);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &unwrapped.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty, .. } = &receiver.ty else {
            return None;
        };
        if !TypeKey::same_definition(&key.declaring_type, ty) {
            return None;
        }
        let first = parts.find_instance_field_by_layout_index(ty, 0, Some(context))?;
        if first.key.name != key.name {
            return None;
        }

        Some(ty.clone())
    }

    /// C# `IsScalarAddressType` (:1028)。
    fn is_scalar_address_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Unknown { .. }
        )
    }

    /// C# `TryStoreDestination` (:1031)。返回 (目的地, 位移)。
    fn try_store_destination(store: &SemanticStatement) -> Option<(&SemanticExpression, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        let index = Self::try_store_destination_index(store)?;
        let destination = &arguments[index as usize];
        if name.as_ref() == "store.unknown" && arguments.len() == 3 {
            return SemanticConstants::try_int64(&arguments[2]).map(|offset| (destination, offset));
        }

        if name.as_ref() == "store.compound" && arguments.len() == 4 {
            return SemanticConstants::try_int64(&arguments[3]).map(|offset| (destination, offset));
        }

        if name.as_ref() == "store.compound"
            && arguments.len() == 3
            && let Some(offset) = SemanticConstants::try_int64(&arguments[2])
            && !matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
        {
            return Some((destination, offset));
        }

        Some((destination, 0))
    }

    /// C# `TryStoreDestinationIndex` (:1066)。
    fn try_store_destination_index(store: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        match (name.as_ref(), arguments.len()) {
            ("store.unknown", len) if len >= 2 => Some(1),
            ("store.compound", 4) => Some(2),
            ("store.compound", 3)
                if matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. })
                    && !matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) =>
            {
                Some(1)
            }
            ("store.compound", 3) => Some(2),
            _ => None,
        }
    }

    /// C# `NextLocalId` (:1091)。
    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max: i32 = -1;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    max = max.max(*id);
                }
            }
        }

        max + 1
    }
}
