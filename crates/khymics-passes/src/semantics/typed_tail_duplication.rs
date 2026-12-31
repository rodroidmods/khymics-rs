//! Port of `Khymics.Decompiler/Semantics/TypedTailDuplication.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

const MAXIMUM_REGION_BLOCKS: usize = 4;

/// clang 把几条臂上相同的尾巴合成一份（汇合块读 φ）。反过来把用到的那一小段抄回每条臂，φ 换成本臂局部。
pub struct TypedTailDuplication;

struct ArmInstance {
    holder: i32,
    index: usize,
    ty: TypeKey,
    is_by_ref: bool,
}

impl TypedTailDuplication {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let mut current = method;
        for _ in 0..24 {
            match split_one(&current, lookup) {
                Some(next) => current = next,
                None => return current,
            }
        }
        current
    }
}

fn split_one(method: &SemanticMethod, lookup: &dyn IInstanceFieldLookup) -> Option<SemanticMethod> {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let predecessors = SemanticFlow::predecessors(method, true, None);
    let mut indirect_targets: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        if matches!(
            block.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        ) {
            for target in SemanticReachability::statement_successors(block) {
                indirect_targets.insert(target);
            }
        }
    }
    let field_locals = field_read_locals(method);
    if field_locals.is_empty() {
        return None;
    }
    let wanted: IndexSet<i32> = field_locals
        .iter()
        .filter_map(|l| match &l.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let mut readers_by_local: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for node in nodes {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && wanted.contains(id)
                {
                    readers_by_local.entry(*id).or_default().insert(block.id);
                }
            }
        }
    }

    for local in &field_locals {
        let local_id = match &local.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => continue,
        };
        let Some(readers) = readers_by_local.get(&local_id) else {
            continue;
        };
        if readers.is_empty() || readers.len() > MAXIMUM_REGION_BLOCKS {
            continue;
        }
        // Region(join) 从 join 沿唯一前驱往下至多走 4 块且须覆盖全部 readers。
        let mut candidate_joins: IndexSet<i32> = IndexSet::new();
        let mut cur = *readers.first().expect("non-empty");
        for _ in 0..MAXIMUM_REGION_BLOCKS {
            candidate_joins.insert(cur);
            let Some(preds) = predecessors.get(&cur) else {
                break;
            };
            if preds.len() != 1 || preds[0] == cur {
                break;
            }
            cur = preds[0];
        }
        for join_id in &candidate_joins {
            let Some(join) = blocks.get(join_id) else {
                continue;
            };
            if indirect_targets.contains(join_id) {
                continue;
            }
            let Some(arms) = predecessors.get(&join.id) else {
                continue;
            };
            if arms.len() < 2 {
                continue;
            }
            let distinct_arms: IndexSet<i32> = arms.iter().copied().collect();
            if distinct_arms.len() != arms.len() {
                continue;
            }
            let Some(region) = region(join, readers, &blocks, &predecessors) else {
                continue;
            };
            if region.iter().any(|b| indirect_targets.contains(&b.id)) {
                continue;
            }
            let mut instances: IndexMap<i32, ArmInstance> = IndexMap::new();
            let mut ok = true;
            for arm_id in arms {
                let Some(arm) = blocks.get(arm_id) else {
                    ok = false;
                    break;
                };
                let ends_branch_here = matches!(arm.statements.last().map(|s| &s.kind),
                    Some(SemanticStatementKind::Branch { target_block }) if *target_block == join.id);
                if !ends_branch_here {
                    ok = false;
                    break;
                }
                match assignment(arm, local_id, &blocks, &predecessors) {
                    Some(instance) => {
                        instances.insert(*arm_id, instance);
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || instances.is_empty() {
                continue;
            }
            let typed_arms: Vec<(TypeKey, bool)> = instances
                .values()
                .map(|item| (item.ty.clone(), item.is_by_ref))
                .collect();
            if !reads_different_fields(&region, local, &typed_arms, lookup) {
                continue;
            }
            return Some(duplicate(method, &blocks, &region, local, &instances));
        }
    }
    None
}

/// 有未落地字段读/写（`load/store(x, 位移)`）的局部；指针型 ManagedByRef 允许 0 偏移。
fn field_read_locals(method: &SemanticMethod) -> Vec<Arc<SemanticExpression>> {
    let mut seen: IndexSet<i32> = IndexSet::new();
    let mut result = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let Some((local, _)) = try_offset_field_store(statement)
                && let SemanticExpressionKind::Local { id, .. } = &local.kind
                && seen.insert(*id)
            {
                result.push(local);
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let Some((local, _)) = try_offset_field_load(&node)
                    && let SemanticExpressionKind::Local { id, .. } = &local.kind
                    && seen.insert(*id)
                {
                    result.push(local);
                }
            }
        }
    }
    result
}

type LocalRef = Arc<SemanticExpression>;

fn try_offset_field_store(statement: &SemanticStatement) -> Option<(LocalRef, i64)> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
        return None;
    }
    let dest = store_destination_index(arguments.len(), arguments.last())?;
    if dest + 1 == arguments.len() {
        return try_address_offset(&arguments[dest], true);
    }
    if dest + 2 == arguments.len() {
        if let SemanticExpressionKind::Local { .. } = &arguments[dest].kind
            && let Some(off) = SemanticConstants::try_int64(&arguments[dest + 1])
        {
            return Some((Arc::new(arguments[dest].clone()), off));
        }
    }
    None
}

/// `AsyncAwaitPlan.StoreDestinationIndex` 的本地镜像（F4 未 port 该成员）：
/// 基址下标 = 最后一个是常数位移时它前面那个，否则是最后一个。
fn store_destination_index(len: usize, last: Option<&SemanticExpression>) -> Option<usize> {
    match len {
        0 | 1 => None,
        2 => Some(1),
        n => {
            if last.is_some_and(|e| SemanticConstants::try_int64(e).is_some()) {
                Some(n - 2)
            } else {
                Some(n - 1)
            }
        }
    }
}

fn try_address_offset(addr: &SemanticExpression, allow_zero: bool) -> Option<(LocalRef, i64)> {
    if allow_zero && matches!(addr.kind, SemanticExpressionKind::Local { .. }) {
        return Some((Arc::new(addr.clone()), 0));
    }
    let (l, r): (&SemanticExpression, &SemanticExpression) = match &addr.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => (left, right),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => (&arguments[0], &arguments[1]),
        _ => return None,
    };
    if let SemanticExpressionKind::Local { id: _, .. } = &l.kind
        && let Some(off) = SemanticConstants::try_int64(r)
        && (allow_zero || off != 0)
    {
        return Some((Arc::new(l.clone()), off));
    }
    if let SemanticExpressionKind::Local { .. } = &r.kind
        && let Some(off) = SemanticConstants::try_int64(l)
        && (allow_zero || off != 0)
    {
        return Some((Arc::new(r.clone()), off));
    }
    None
}

fn try_offset_field_load(node: &Arc<SemanticExpression>) -> Option<(LocalRef, i64)> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &node.kind
    else {
        return None;
    };
    if !name.as_ref().starts_with("load.") {
        return None;
    }
    if arguments.len() == 2
        && let SemanticExpressionKind::Local { id: _, .. } = &arguments[0].kind
        && let Some(off) = SemanticConstants::try_int64(&arguments[1])
        && (off != 0 || matches!(arguments[0].ty, TypeConstraint::ManagedByRef { .. }))
    {
        return Some((Arc::new(arguments[0].clone()), off));
    }
    if arguments.len() == 1 {
        let allow_zero = matches!(arguments[0].ty, TypeConstraint::ManagedByRef { .. });
        return try_address_offset(&arguments[0], allow_zero);
    }
    None
}

/// 从汇合块往下、只有一个前驱的直线段，要盖住全部读。
fn region(
    join: &SemanticBlock,
    readers: &IndexSet<i32>,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
) -> Option<Vec<SemanticBlock>> {
    let mut region = vec![join.clone()];
    let mut pending: IndexSet<i32> = readers.clone();
    pending.shift_remove(&join.id);
    while !pending.is_empty() {
        if region.len() >= MAXIMUM_REGION_BLOCKS {
            return None;
        }
        let last = region.last().expect("region non-empty");
        let mut successors: Vec<i32> = Vec::new();
        for succ in SemanticReachability::successors(last) {
            if blocks.contains_key(&succ)
                && predecessors
                    .get(&succ)
                    .is_some_and(|above| above.len() == 1)
                && !successors.contains(&succ)
            {
                successors.push(succ);
            }
        }
        let mut next = successors.iter().copied().find(|id| pending.contains(id));
        if next.is_none() && successors.len() == 1 {
            next = Some(successors[0]);
        }
        let next = next?;
        region.push(blocks[&next].clone());
        pending.shift_remove(&next);
    }
    Some(region)
}

fn assignment(
    arm: &SemanticBlock,
    local: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
) -> Option<ArmInstance> {
    let mut current = arm.clone();
    for _ in 0..4 {
        for index in (0..current.statements.len()).rev() {
            if let SemanticStatementKind::Assign { target, value } = &current.statements[index].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
            {
                if matches!(
                    value.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                ) {
                    if let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &value.ty {
                        return Some(ArmInstance {
                            holder: current.id,
                            index,
                            ty: ty.clone(),
                            is_by_ref: false,
                        });
                    }
                    if let TypeConstraint::ManagedByRef { ty: Some(ty), .. } = &value.ty {
                        return Some(ArmInstance {
                            holder: current.id,
                            index,
                            ty: ty.clone(),
                            is_by_ref: true,
                        });
                    }
                }
                return None;
            }
        }
        let above = predecessors.get(&current.id)?;
        if above.len() != 1 {
            return None;
        }
        let upper = blocks.get(&above[0])?;
        let ends_here = matches!(upper.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == current.id);
        if !ends_here {
            return None;
        }
        current = upper.clone();
    }
    None
}

fn reads_different_fields(
    region: &[SemanticBlock],
    local: &Arc<SemanticExpression>,
    typed_arms: &[(TypeKey, bool)],
    lookup: &dyn IInstanceFieldLookup,
) -> bool {
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return false,
    };
    let mut distinct: Vec<(TypeKey, bool)> = Vec::new();
    for item in typed_arms {
        if !distinct.contains(item) {
            distinct.push(item.clone());
        }
    }
    let mut distinct_types: Vec<TypeKey> = Vec::new();
    for (ty, _) in &distinct {
        if !distinct_types.contains(ty) {
            distinct_types.push(ty.clone());
        }
    }
    if distinct_types.len() < 2 {
        return false;
    }
    let differs_at = |offset: i64,
                      distinct: &[(TypeKey, bool)],
                      distinct_types: &[TypeKey],
                      lookup: &dyn IInstanceFieldLookup|
     -> bool {
        // 非 ManagedByRef 的类对象 0 偏移是 Il2CppClass* 对象头，不算托管字段。
        if offset == 0
            && distinct.iter().any(|(_, is_by_ref)| {
                !is_by_ref && lookup.is_value_type(&distinct_types[0], None) != Some(true)
            })
        {
            // C# checks per distinct item; approximate with the first type's value-ness
            // is wrong per-item, so re-check properly below via any().
            let any_non_value = distinct
                .iter()
                .any(|(ty, is_by_ref)| !is_by_ref && lookup.is_value_type(ty, None) != Some(true));
            if any_non_value {
                return false;
            }
        }
        let fields: Vec<Option<FieldKey>> = distinct_types
            .iter()
            .map(|ty| lookup.find_instance_field(ty, offset, None).map(|b| b.key))
            .collect();
        if fields.iter().all(|f| f.is_some()) {
            let first = fields[0].clone();
            if fields.iter().skip(1).any(|f| *f != first) {
                return true;
            }
        }
        let covering: Vec<Option<FieldKey>> = distinct_types
            .iter()
            .map(|ty| covering_field_key(ty, offset, lookup))
            .collect();
        covering.iter().all(|k| k.is_some()) && covering.iter().skip(1).any(|k| *k != covering[0])
    };

    for block in region {
        for statement in block.statements.iter() {
            if let Some((stored, store_off)) = try_offset_field_store(statement)
                && matches!(&stored.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && differs_at(store_off, &distinct, &distinct_types, lookup)
            {
                return true;
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let Some((read, load_off)) = try_offset_field_load(&node)
                    && matches!(&read.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    && differs_at(load_off, &distinct, &distinct_types, lookup)
                {
                    return true;
                }
            }
        }
    }
    // 几条臂是元素类型不同的数组：汇合后经 φ 写/读元素时同样按臂抄回。
    distinct_types
        .iter()
        .all(|ty| ManagedArrayType::is_array_key(ty))
        && region
            .iter()
            .flat_map(|b| b.statements.iter())
            .any(|statement| accesses_element_through(statement, local_id))
}

fn covering_field_key(
    ty: &TypeKey,
    offset: i64,
    lookup: &dyn IInstanceFieldLookup,
) -> Option<FieldKey> {
    if let Some(exact) = lookup.find_instance_field(ty, offset, None) {
        return Some(exact.key);
    }
    if offset <= 0 || lookup.is_value_type(ty, None) != Some(true) {
        return None;
    }
    let fields = lookup.value_type_instance_fields(ty, None)?;
    let mut best: Option<&super::semantic_resolvers::ValueTypeField> = None;
    for field in fields.iter() {
        if field.offset as i64 <= offset && best.is_none_or(|b| field.offset > b.offset) {
            best = Some(field);
        }
    }
    best.map(|field| field.key.clone())
}

/// 这一句经局部做的、不是读长度（位移 24）的访存。
fn accesses_element_through(statement: &SemanticStatement, local: i32) -> bool {
    let mentions = |expression: &SemanticExpression| -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
    };
    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
        && arguments.len() > 1
        && arguments[1..].iter().any(mentions)
    {
        return true;
    }
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|node| {
            matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref().starts_with("load.")
                    && !arguments.is_empty()
                    && !matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
                    && mentions(&arguments[0]))
        })
}

fn duplicate(
    method: &SemanticMethod,
    blocks: &IndexMap<i32, SemanticBlock>,
    region: &[SemanticBlock],
    local: &Arc<SemanticExpression>,
    instances: &IndexMap<i32, ArmInstance>,
) -> SemanticMethod {
    let local_id = match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return method.clone(),
    };
    let mut next_block = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut next_local = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let mut result: IndexMap<i32, SemanticBlock> = blocks.clone();
    for (arm_id, instance) in instances {
        let arm_ty = if instance.is_by_ref {
            TypeConstraint::ManagedByRef {
                ty: Some(instance.ty.clone()),
                evidence: local.evidence.clone(),
                direction: khymics_core::ir::ByRefDirection::Ref,
                erased_reference: false,
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(instance.ty.clone()),
                evidence: local.evidence.clone(),
            }
        };
        let own = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: next_local,
                preferred_name: match &local.kind {
                    SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.clone(),
                    _ => None,
                },
                ssa_identity: 0,
            },
            ty: arm_ty,
            evidence: local.evidence.clone(),
        });
        next_local += 1;
        let mut map: IndexMap<i32, i32> = IndexMap::new();
        for block in region {
            map.insert(block.id, next_block);
            next_block += 1;
        }
        for block in region {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    let renamed = SemanticExpressionMap::map_statement(statement, &|node: Arc<SemanticExpression>| {
                        if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                            own.clone()
                        } else {
                            node
                        }
                    });
                    retarget(renamed, &map)
                })
                .collect();
            result.insert(
                map[&block.id],
                SemanticBlock::with_exception_successors(
                    map[&block.id],
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
        let holder = result.get(&instance.holder).cloned().expect("holder");
        let mut holder_statements = holder.statements.to_vec();
        if let SemanticStatementKind::Assign { value, .. } =
            &mut holder_statements[instance.index].kind
        {
            let _ = value;
        }
        if let SemanticStatementKind::Assign { target, .. } =
            &mut holder_statements[instance.index].kind
        {
            *target = own.clone();
        }
        result.insert(
            instance.holder,
            SemanticBlock::with_exception_successors(
                instance.holder,
                holder_statements,
                holder.exception_successors.clone(),
            ),
        );
        let arm = result.get(arm_id).cloned().expect("arm");
        let mut arm_statements = arm.statements.to_vec();
        let last_idx = arm_statements.len() - 1;
        arm_statements[last_idx] = retarget(arm_statements[last_idx].clone(), &map);
        result.insert(
            *arm_id,
            SemanticBlock::with_exception_successors(
                *arm_id,
                arm_statements,
                arm.exception_successors.clone(),
            ),
        );
    }
    let mut ordered: Vec<SemanticBlock> = result.into_values().collect();
    ordered.sort_by_key(|b| b.id);
    let rebuilt = AccessPathFolding::with_blocks(method, ordered);
    SemanticReachability::keep_reachable(&rebuilt, &IndexMap::<i32, SemanticBlock>::new())
}

fn retarget(statement: SemanticStatement, map: &IndexMap<i32, i32>) -> SemanticStatement {
    let kind = match &statement.kind {
        SemanticStatementKind::Branch { target_block } => SemanticStatementKind::Branch {
            target_block: map.get(target_block).copied().unwrap_or(*target_block),
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatementKind::ConditionalBranch {
            condition: condition.clone(),
            true_block: map.get(true_block).copied().unwrap_or(*true_block),
            false_block: map.get(false_block).copied().unwrap_or(*false_block),
        },
        _ => return statement,
    };
    SemanticStatement {
        kind,
        evidence: statement.evidence.clone(),
    }
}
