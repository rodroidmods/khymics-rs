//! Port of `Khymics.Decompiler/Semantics/AllocationCtorFolding.cs` (3018 lines).
//!
//! 把 IL2CPP 的 `newobj` 展开折回一次 `new T(args)`：分配的唯一实参是
//! `metadata.type::T`，随后对同一个局部调 `metadata.method::T::.ctor`（或已经定名的 `.ctor`）。
//!
//! 共用入口 `type_of_unknown_new` / `inlined_parameterless_constructor` /
//! `single_assignments` / `add_agreed_type_literals` / `is_bare_object_new` /
//! `is_not_constructible` 已落地（完整逻辑）。
//! `Apply` 主体（C# 42–310）已逐臂接线：`TryFoldInlined`（1158）、`TryFindAllocation`（878）、
//! `FindCtor`（1203）、`ForkedCtors`（551）、`CopiesBeforeCtor`/`UsedBeforeCtor`/
//! `AssignedBetween`（733–876）、`OverwrittenBeforeRead`（1309）、`UsedAsObject`（1374）、
//! `HasUnresolvedCtorUsage`（1473）、`LocalUsedAsFloat`（1522）、下沉汇合与四条尾巴
//! （`StripMethodInfoChildren` 2231、`DropStaleObjectNewWrites` 2379 含
//! `RewriteClosedCollectionWrites` 2490 与 `DropUnreadConstructedAllocations` 2771、
//! `ReplaceLeftoverObjectNewUses` 2604）。`DistributeTableAllocations` 与
//! `SinkMergedAllocations`（含 `TryMatchCtor` 全链：MethodInfo/委托方法组/间接委托绑定、
//! UsageOnly）此前已落地。
//! NOTE(port): `RuntimeIntrinsic.Operation` 在 Rust core 无字段（C# 的
//! `Operation: null or ObjectNew` / `Operation: null` 门控），相关拒绝只剩名字判据
//! （`call.unknown`/`object_new`/`call.indirect`），与 family 既有 NOTE 一致。
//! NOTE(port): 无参构造守卫 `(fields as IConstructorSignatureLookup)?.HasInstanceConstructor(type, 0) == false`
//! 在 Rust 侧 `fields: Option<&dyn IInstanceFieldLookup>` 不可下转型，恒不命中。
//! `FactDbVirtualDispatchResolver.TryParseTypeUsageName/TypeKeyFromFullName` 本地镜像。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::compiler_generated_names::CompilerGeneratedNames;
use super::delegate_types::DelegateTypes;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    IConstructorSignatureLookup, IInstanceFieldLookup, INamedMethodResolver,
};
use super::semantic_substitution::SemanticSubstitution;

pub struct AllocationCtorFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct AllocationCtorFolding;

const METADATA_TYPE_PREFIX: &str = "metadata.type:";
const METADATA_METHOD_PREFIX: &str = "metadata.method:";

impl AllocationCtorFolding {
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> AllocationCtorFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::NEW_OBJECT) {
            return AllocationCtorFoldingResult {
                method,
                folded: 0,
            };
        }
        // C# Apply 第一步；其折叠不计入 Folded（只数主体配对折叠）。
        let method = Self::distribute_table_allocations(method);
        let (method, merged_folded) = Self::sink_merged_allocations(method, resolver, fields);
        if merged_folded > 0 {
            let rest = Self::apply(method, resolver, fields);
            return AllocationCtorFoldingResult {
                method: rest.method,
                folded: rest.folded + merged_folded,
            };
        }
        // ---- Apply 主体（C# 42–310） ----
        let mut assignments = Self::single_assignments(&method);
        Self::add_agreed_type_literals(&method, &mut assignments);
        let mut rewritten_map: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut folded = 0i32;
        let mut removed_ctors: IndexSet<(i32, usize)> = IndexSet::new();
        let mut sunk_ctors: IndexMap<(i32, usize), SemanticStatement> = IndexMap::new();
        let mut sunk_locals: IndexMap<i32, (i32, usize)> = IndexMap::new();
        let mut removed_allocations: IndexSet<(i32, usize)> = IndexSet::new();
        let mut trailing_copies: IndexMap<(i32, usize), Vec<SemanticStatement>> = IndexMap::new();
        let mut removed_copies: IndexSet<(i32, usize)> = IndexSet::new();
        let successors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|b| (b.id, SemanticReachability::successors(b)))
            .collect();
        let mut allocation_sites: IndexMap<i32, i32> = IndexMap::new();
        let mut copied_allocation_sites: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && Self::type_of_unknown_new(value, &assignments, false).is_some()
                {
                    *allocation_sites.entry(*id).or_insert(0) += 1;
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(value.kind, SemanticExpressionKind::Local { .. })
                    && Self::type_of_unknown_new(value, &assignments, true).is_some()
                {
                    *copied_allocation_sites.entry(*id).or_insert(0) += 1;
                }
            }
        }

        let blocks_snapshot: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        for block in method.blocks.clone() {
            let mut statements: Vec<SemanticStatement> = rewritten_map
                .get(&block.id)
                .map(|b| b.statements.to_vec())
                .unwrap_or_else(|| block.statements.to_vec());
            let mut changed = false;
            let mut index = 0usize;
            while index < statements.len() {
                let statement = statements[index].clone();
                if let Some(inlined) = try_fold_inlined(&statement, &assignments, resolver, fields)
                {
                    statements[index] = inlined;
                    changed = true;
                    folded += 1;
                    index += 1;
                    continue;
                }
                let Some(allocation) =
                    try_find_allocation(&statement, &method, &assignments, resolver)
                else {
                    index += 1;
                    continue;
                };
                if matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                    if matches!(value.kind, SemanticExpressionKind::Local { .. }))
                    && copied_allocation_sites
                        .get(&allocation.local_id)
                        .copied()
                        .unwrap_or(0)
                        > 1
                {
                    index += 1;
                    continue;
                }
                if Self::is_not_constructible(&allocation.ty) {
                    index += 1;
                    continue;
                }
                if let Some(sunk_site) = sunk_locals.get(&allocation.local_id).copied()
                    && !Self::local_used_between(
                        &method,
                        &successors,
                        block.id,
                        index as i32,
                        sunk_site.0,
                        sunk_site.1 as i32,
                        allocation.local_id,
                    )
                {
                    removed_allocations.insert((block.id, index));
                    folded += 1;
                    index += 1;
                    continue;
                }
                if let Some(ctor) = find_ctor(
                    &method,
                    allocation.local_id,
                    &allocation.ty,
                    resolver,
                    &assignments,
                    &removed_ctors,
                    block.id,
                    index,
                ) {
                    if ctor.block_id != block.id
                        && let Some(forks) = forked_ctors(
                            &method,
                            &successors,
                            &allocation,
                            &ctor,
                            resolver,
                            &assignments,
                            &removed_ctors,
                            block.id,
                            index,
                        )
                    {
                        for fork in &forks {
                            sunk_ctors.insert(
                                (fork.block_id, fork.statement_index),
                                constructed_assign(&allocation, fork, &assignments, fields),
                            );
                            removed_ctors.insert((fork.block_id, fork.statement_index));
                        }
                        removed_allocations.insert((block.id, index));
                        folded += forks.len() as i32;
                        index += 1;
                        continue;
                    }
                    let created = constructed_assign(&allocation, &ctor, &assignments, fields);
                    let argument_exprs: Vec<SemanticExpression> = ctor
                        .arguments
                        .iter()
                        .map(|arg| {
                            (*Self::usage_only(&Arc::new(arg.clone()), &assignments)).clone()
                        })
                        .collect();
                    let assigned_between = assigned_between(
                        &method,
                        &successors,
                        block.id,
                        index,
                        ctor.block_id,
                        ctor.statement_index,
                        &argument_exprs,
                        &assignments,
                    );
                    let used_before = used_before_ctor(
                        &method,
                        &successors,
                        block.id,
                        index,
                        ctor.block_id,
                        ctor.statement_index,
                        allocation.local_id,
                    );
                    if ((ctor.block_id != block.id
                        && allocation_sites
                            .get(&allocation.local_id)
                            .copied()
                            .unwrap_or(0)
                            > 1)
                        || assigned_between)
                        && !used_before
                    {
                        sunk_ctors.insert((ctor.block_id, ctor.statement_index), created);
                        sunk_locals
                            .insert(allocation.local_id, (ctor.block_id, ctor.statement_index));
                        removed_allocations.insert((block.id, index));
                    } else if assigned_between
                        && let Some(copies) = copies_before_ctor(
                            &method,
                            &successors,
                            block.id,
                            index,
                            ctor.block_id,
                            ctor.statement_index,
                            allocation.local_id,
                        )
                    {
                        sunk_ctors.insert((ctor.block_id, ctor.statement_index), created);
                        sunk_locals
                            .insert(allocation.local_id, (ctor.block_id, ctor.statement_index));
                        removed_allocations.insert((block.id, index));
                        trailing_copies.insert(
                            (ctor.block_id, ctor.statement_index),
                            copies.iter().map(|(_, stmt)| stmt.clone()).collect(),
                        );
                        for (copy_index, _) in &copies {
                            removed_copies.insert((ctor.block_id, *copy_index));
                        }
                    } else if assigned_between {
                        index += 1;
                        continue;
                    } else {
                        statements[index] = created;
                        changed = true;
                    }
                    folded += 1;
                    removed_ctors.insert((ctor.block_id, ctor.statement_index));
                    index += 1;
                    continue;
                }
                // 无 .ctor 且读前被盖掉：删掉这次分配。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id: dead_id, .. } = &target.kind
                    && Self::type_of_unknown_new(
                        match &statement.kind {
                            SemanticStatementKind::Assign { value, .. } => value,
                            _ => unreachable!(),
                        },
                        &assignments,
                        false,
                    )
                    .is_some()
                    && overwritten_before_read(
                        &blocks_snapshot,
                        &successors,
                        block.id,
                        index,
                        *dead_id,
                    )
                {
                    removed_allocations.insert((block.id, index));
                    folded += 1;
                    index += 1;
                    continue;
                }
                // object_new(klass) 本身就是 new T() 的收尾臂（C# 211–249）。
                let skip_bare = {
                    let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                        index += 1;
                        continue;
                    };
                    matches!(value.kind, SemanticExpressionKind::NewObject { .. })
                        || Self::type_of_unknown_new(value, &assignments, false).is_none()
                        || has_unresolved_ctor_usage(
                            &method,
                            allocation.local_id,
                            &assignments,
                            &removed_ctors,
                        )
                        || (!allocation.arguments.is_empty()
                            && local_used_as_float(&method, allocation.local_id))
                        || !used_as_object(&method, allocation.local_id)
                        || (allocation.arguments.is_empty()
                            && fields.is_some_and(|f| {
                                // C# `(fields as IConstructorSignatureLookup)?.HasInstanceConstructor(type, 0) == false`
                                f.constructor_signatures_lookup()
                                    .and_then(|ctors| {
                                        ctors.has_instance_constructor(&allocation.ty, 0)
                                    })
                                    == Some(false)
                            }))
                };
                if skip_bare {
                    index += 1;
                    continue;
                }
                let extras_type = Self::refine(&allocation.ty, &allocation.arguments, &assignments);
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: allocation.target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: extras_type.clone(),
                                arguments: Arc::from(allocation.arguments.clone()),
                                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            ty: Self::created_type(&extras_type, &allocation.evidence, fields),
                            evidence: allocation.evidence.clone(),
                        }),
                    },
                    evidence: allocation.evidence.clone(),
                };
                changed = true;
                folded += 1;
                index += 1;
            }
            if changed {
                rewritten_map.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded != 0 {
            let mut edits: IndexMap<i32, Vec<usize>> = IndexMap::new();
            let mut all_sites: Vec<(i32, usize)> = Vec::new();
            all_sites.extend(removed_ctors.iter().copied());
            all_sites.extend(removed_allocations.iter().copied());
            all_sites.extend(removed_copies.iter().copied());
            all_sites.extend(sunk_ctors.keys().copied());
            for site in all_sites {
                edits.entry(site.0).or_default().push(site.1);
            }
            for (block_id, indices) in edits {
                let Some(block) = rewritten_map.get(&block_id).cloned() else {
                    continue;
                };
                let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
                let mut unique_indices: Vec<usize> = indices.clone();
                unique_indices.sort_unstable();
                unique_indices.dedup();
                for statement_index in unique_indices.into_iter().rev() {
                    if statement_index >= statements.len() {
                        continue;
                    }
                    if let Some(sunk) = sunk_ctors.get(&(block_id, statement_index)) {
                        statements[statement_index] = sunk.clone();
                        if let Some(moved) = trailing_copies.get(&(block_id, statement_index)) {
                            for (offset, moved_stmt) in moved.iter().enumerate() {
                                statements.insert(statement_index + 1 + offset, moved_stmt.clone());
                            }
                        }
                    } else {
                        statements.remove(statement_index);
                    }
                }
                rewritten_map.insert(
                    block_id,
                    SemanticBlock {
                        id: block_id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let current = if folded == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten_map)
        };
        let stripped = strip_method_info_children(current);
        let (stripped, stale_folded) = drop_stale_object_new_writes(stripped, fields);
        let (final_method, leftover_folded) = replace_leftover_object_new_uses(stripped);
        AllocationCtorFoldingResult {
            method: final_method,
            folded: folded + stale_folded + leftover_folded,
        }
    }

    /// `x = const.lookup(selector, T0字面量, …)` 后面对 x 调基类 .ctor 时，
    /// 这个 .ctor 是同一个基类构造，说明不了具体类型；表里每一项才是 `x = i switch { 0 => new T0(a, b), … }`。
    fn distribute_table_allocations(method: SemanticMethod) -> SemanticMethod {
        let mut rewritten: Option<IndexMap<i32, SemanticBlock>> = None;
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut entered: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for successor in super::semantic_reachability::SemanticReachability::successors(block) {
                *entered.entry(successor).or_insert(0) += 1;
            }
        }

        for block in &method.blocks {
            let mut index = 0;
            while index < block.statements.len() {
                let statement = &block.statements[index];
                let SemanticStatementKind::Assign {
                    target: allocated_target,
                    value: allocation_value,
                } = &statement.kind
                else {
                    index += 1;
                    continue;
                };
                let SemanticExpressionKind::Local {
                    id: allocated_id, ..
                } = &allocated_target.kind
                else {
                    index += 1;
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: alloc_name,
                    arguments: alloc_args,
                    ..
                } = &allocation_value.kind
                else {
                    index += 1;
                    continue;
                };
                // NOTE(port): C# 的 `Operation: null or ObjectNew` 在 Rust core 无 operation 字段，
                // 只按名字 + const.lookup 第一实参认（见文件头）。
                if !matches!(alloc_name.as_ref(), "call.unknown" | "object_new")
                    || alloc_args.is_empty()
                {
                    index += 1;
                    continue;
                }
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: table_name,
                    arguments: table_args,
                    ..
                } = &alloc_args[0].kind
                else {
                    index += 1;
                    continue;
                };
                if table_name.as_ref() != "const.lookup" || table_args.len() < 2 {
                    index += 1;
                    continue;
                }
                let selector = table_args[0].clone();
                let allocated_id = *allocated_id;

                // 紧跟着的那句，或调用结束基本块之后唯一后继的第一句。
                let mut ctor_block = block.clone();
                let mut ctor_index = index + 1;
                if ctor_index < block.statements.len()
                    && let SemanticStatementKind::Branch { target_block } =
                        &block.statements[ctor_index].kind
                    && entered.get(target_block).copied().unwrap_or(0) == 1
                    && let Some(next_block) = blocks.get(target_block)
                {
                    ctor_block = next_block.clone();
                    ctor_index = 0;
                }

                if ctor_index >= ctor_block.statements.len() {
                    index += 1;
                    continue;
                }
                let SemanticStatementKind::Expression { value: ctor_expr } =
                    &ctor_block.statements[ctor_index].kind
                else {
                    index += 1;
                    continue;
                };
                let SemanticExpressionKind::Call {
                    method: Some(ctor_method),
                    receiver: Some(constructed),
                    arguments: ctor_arguments,
                    parameter_types: ctor_parameter_types,
                    ..
                } = &ctor_expr.kind
                else {
                    index += 1;
                    continue;
                };
                if ctor_method.name.as_ref() != ".ctor"
                    || !matches!(&constructed.kind, SemanticExpressionKind::Local { id, .. } if *id == allocated_id)
                {
                    index += 1;
                    continue;
                }
                let constructing = ctor_method.declaring_type.clone();
                let ctor_evidence = ctor_expr.evidence.clone();

                let mut arms: Vec<SemanticExpression> = vec![selector.clone()];
                for entry in table_args.iter().skip(1) {
                    let Some(ty) = Self::type_literal(entry) else {
                        break;
                    };
                    arms.push(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: ty.clone(),
                            arguments: ctor_arguments.clone(),
                            parameter_types: ctor_parameter_types.clone(),
                            members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                            collection_items: Arc::from(Vec::<
                                khymics_core::ir::CollectionInitializerItem,
                            >::new()),
                        },
                        ty: TypeConstraint::ManagedReference {
                            ty: Some(ty),
                            evidence: ctor_evidence.clone(),
                        },
                        evidence: ctor_evidence.clone(),
                    });
                }
                if arms.len() != table_args.len() {
                    index += 1;
                    continue;
                }

                let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
                let new_table_value = with_intrinsic_arguments_and_type(
                    &alloc_args[0],
                    arms,
                    TypeConstraint::ManagedReference {
                        ty: Some(constructing),
                        evidence: ctor_evidence.clone(),
                    },
                );
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: allocated_target.clone(),
                        value: new_table_value,
                    },
                    evidence: statement.evidence.clone(),
                };
                if ctor_block.id == block.id {
                    statements.remove(ctor_index);
                } else {
                    let mut ctor_statements: Vec<SemanticStatement> =
                        ctor_block.statements.to_vec();
                    ctor_statements.remove(ctor_index);
                    rewritten.get_or_insert_with(IndexMap::new).insert(
                        ctor_block.id,
                        SemanticBlock {
                            id: ctor_block.id,
                            statements: Arc::from(ctor_statements),
                            exception_successors: ctor_block.exception_successors.clone(),
                        },
                    );
                }
                rewritten.get_or_insert_with(IndexMap::new).insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
                break;
            }
        }

        match rewritten {
            None => method,
            Some(rewritten) => super::semantic_reachability::SemanticReachability::keep_reachable(
                &method, &rewritten,
            ),
        }
    }

    fn type_literal(entry: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &entry.kind else {
            return None;
        };
        if !name.starts_with(METADATA_TYPE_PREFIX) {
            return None;
        }
        let (assembly, full_name) = try_parse_type_usage_name(name)?;
        type_key_from_full_name(&assembly, &full_name)
    }

    /// 分配的 T 和调到的构造不是一个类，调用点上的实参是基类构造的：内联掉的是 `T() : base(常量)`。
    /// T 自己没有这么多形参的构造、只有无参的时，源码就是 `new T()`。
    pub fn inlined_parameterless_constructor(
        created: &TypeKey,
        owner: Option<&TypeKey>,
        argument_count: i32,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> bool {
        let Some(declared) = owner else {
            return false;
        };
        argument_count > 0
            && !TypeKey::same_definition(declared, created)
            && constructors
                .is_some_and(|c| c.has_instance_constructor(created, argument_count) == Some(false))
            && constructors.is_some_and(|c| c.has_instance_constructor(created, 0) == Some(true))
    }

    pub fn type_of_unknown_new(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        follow_locals: bool,
    ) -> Option<TypeKey> {
        let current = if follow_locals {
            Self::unwrap(expression, assignments)
        } else {
            expression.clone()
        };
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &current.kind
            && arguments.is_empty()
        {
            return Some(object_type.clone());
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "object_new") || arguments.is_empty() {
            return None;
        }
        // 已经绑到别的运行时帮手的调用（`Box(klass, &value)`、IsInst、CastClass……）第一实参同样是 klass，
        // 但它不是分配。NOTE(port): Rust RuntimeIntrinsic 无 operation 字段，此拒绝缺失。
        let klass = Arc::new(arguments[0].clone());
        if let Some(constructed) = Self::constructed_type_of(&klass, assignments) {
            return Some(constructed);
        }
        let type_name = Self::type_name_of(&klass, assignments)?;
        let (assembly, full_name) = try_parse_type_usage_name(&type_name)?;
        type_key_from_full_name(&assembly, &full_name)
    }

    fn constructed_type_of(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        let current = Self::unwrap(expression, assignments);
        // 只有 klass 字面量才说明「这是在分配那个类」。
        if Self::type_name_of_inner(&current).is_some()
            && matches!(&current.ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if key.is_constructed())
        {
            match &current.ty {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
                _ => None,
            }
        } else {
            None
        }
    }

    fn type_name_of(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<String> {
        let current = Self::unwrap(expression, assignments);
        Self::type_name_of_inner(&current)
    }

    fn type_name_of_inner(expression: &SemanticExpression) -> Option<String> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        if name.starts_with(METADATA_TYPE_PREFIX) {
            return Some(name.to_string());
        }
        // TypeHandle 末趟会把 TypeInfo 收成 `typeof:T`。object_new 仍吃 klass。
        const TYPEOF_PREFIX: &str = "typeof:";
        name.strip_prefix(TYPEOF_PREFIX)
            .map(|rest| format!("{}{}", METADATA_TYPE_PREFIX, rest))
    }

    pub(crate) fn unwrap(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut visited = IndexMap::new();
        loop {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if visited.contains_key(id) {
                break;
            }
            visited.insert(*id, ());
            match assignments.get(id) {
                Some(definition) => current = definition.clone(),
                None => break,
            }
        }
        current
    }

    /// 各条臂分配到同一组局部、汇合处一次 .ctor：整组改写为汇合处 `L = new T(args); R = L`。
    fn sink_merged_allocations(
        method: SemanticMethod,
        resolver: Option<&dyn INamedMethodResolver>,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let assignments = Self::single_assignments(&method);
        let mut assigned_at: IndexMap<
            i32,
            Vec<(i32, usize, Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        > = IndexMap::new();
        let mut readers: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
        let statements_by_id: IndexMap<i32, Arc<[SemanticStatement]>> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.statements.clone()))
            .collect();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                {
                    let id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    assigned_at.entry(id).or_default().push((
                        block.id,
                        index,
                        target.clone(),
                        value.clone(),
                    ));
                }
                let mut counted: IndexMap<i32, i32> = IndexMap::new();
                SemanticSubstitution::count_uses_statement(statement, &mut counted);
                for (id, count) in counted {
                    let read = readers.entry(id).or_default();
                    for _ in 0..count {
                        read.push((block.id, index));
                    }
                }
            }
        }

        let successors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, SemanticReachability::successors(block)))
            .collect();
        let mut removed: IndexSet<(i32, usize)> = IndexSet::new();
        let mut replaced: IndexMap<(i32, usize), Vec<SemanticStatement>> = IndexMap::new();

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Expression { value } = &statement.kind else {
                    continue;
                };
                let Some((receiver, arguments, parameter_types)) =
                    Self::try_match_ctor(value, &assignments, resolver)
                else {
                    continue;
                };
                let SemanticExpressionKind::Local {
                    id: constructed_id, ..
                } = &receiver.kind
                else {
                    continue;
                };
                let constructed_id = *constructed_id;
                let Some(arms) = assigned_at.get(&constructed_id) else {
                    continue;
                };
                if arms.len() < 2 {
                    continue;
                }
                let Some((arm_type, sources)) = Self::arm_allocations(arms, &assignments) else {
                    continue;
                };
                if Self::is_not_constructible(&arm_type) {
                    continue;
                }
                if let Some(owner) = Self::ctor_owner(value)
                    && !TypeKey::same_definition(&owner, &arm_type)
                {
                    continue;
                }
                let Some(group) = Self::copy_group(&sources, &readers, &statements_by_id) else {
                    continue;
                };
                if !group.contains(&constructed_id) {
                    continue;
                }
                let Some(copies) = Self::group_copies(
                    &group,
                    &sources,
                    &assigned_at,
                    &method,
                    &successors,
                    block.id,
                    index,
                ) else {
                    continue;
                };

                for source in &sources {
                    let (allocation_block, allocation_index, _, _) = assigned_at[source][0];
                    removed.insert((allocation_block, allocation_index));
                }
                for copy in &copies {
                    removed.insert(*copy);
                }

                let refined = Self::refine(&arm_type, &arguments, &assignments);
                let created_args: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|argument| {
                        (*Self::usage_only(&Arc::new(argument.clone()), &assignments)).clone()
                    })
                    .collect();
                let mut replacement: Vec<SemanticStatement> = vec![SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: receiver.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: refined.clone(),
                                arguments: Arc::from(created_args),
                                parameter_types: parameter_types.clone(),
                                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            ty: Self::created_type(&refined, &value.evidence, fields),
                            evidence: value.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                }];
                let mut others: Vec<i32> = group
                    .iter()
                    .copied()
                    .filter(|member| *member != constructed_id)
                    .collect();
                others.sort_unstable();
                for member in others {
                    replacement.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: assigned_at[&member][0].2.clone(),
                            value: receiver.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                }
                replaced.insert((block.id, index), replacement);
            }
        }

        if replaced.is_empty() {
            return (method, 0);
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let touched = replaced
                .keys()
                .any(|(site_block, _)| *site_block == block.id)
                || removed
                    .iter()
                    .any(|(site_block, _)| *site_block == block.id);
            if !touched {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(with) = replaced.get(&(block.id, index)) {
                    statements.extend(with.iter().cloned());
                } else if !removed.contains(&(block.id, index)) {
                    statements.push(statement.clone());
                }
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            replaced.len() as i32,
        )
    }

    /// 每条臂都是 `L = a_k`，a_k 只赋值一次、赋的是同一种类型的新分配。
    fn arm_allocations(
        arms: &[(i32, usize, Arc<SemanticExpression>, Arc<SemanticExpression>)],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(TypeKey, Vec<i32>)> {
        let mut found_type: Option<TypeKey> = None;
        let mut sources: Vec<i32> = Vec::new();
        for (_, _, _, arm_value) in arms {
            let SemanticExpressionKind::Local { id: source, .. } = &arm_value.kind else {
                return None;
            };
            let allocated = assignments.get(source)?;
            let allocated_type = Self::type_of_unknown_new(allocated, assignments, false)?;
            if let Some(seen) = &found_type
                && !TypeKey::same_definition(seen, &allocated_type)
            {
                return None;
            }
            if sources.contains(source) {
                return None;
            }
            found_type.get_or_insert_with(|| allocated_type.clone());
            sources.push(*source);
        }
        found_type.map(|ty| (ty, sources))
    }

    /// 各条臂的分配只被读去拷贝，拷进的是同一组局部。
    fn copy_group(
        sources: &[i32],
        readers: &IndexMap<i32, Vec<(i32, usize)>>,
        statements_by_id: &IndexMap<i32, Arc<[SemanticStatement]>>,
    ) -> Option<IndexSet<i32>> {
        let mut group: Option<IndexSet<i32>> = None;
        for source in sources {
            let mut targets: IndexSet<i32> = IndexSet::new();
            for (read_block, read_index) in readers.get(source).cloned().unwrap_or_default() {
                let statement = &statements_by_id[&read_block][read_index];
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    return None;
                };
                let (
                    SemanticExpressionKind::Local { id: target_id, .. },
                    SemanticExpressionKind::Local { id: copied, .. },
                ) = (&target.kind, &value.kind)
                else {
                    return None;
                };
                if copied != source {
                    return None;
                }
                targets.insert(*target_id);
            }
            match &group {
                None => group = Some(targets),
                Some(existing) => {
                    if *existing != targets {
                        return None;
                    }
                }
            }
        }
        group
    }

    /// 这组局部的每次赋值都是这些分配的拷贝、一条臂一次，拷贝之后到 .ctor 之间没人碰它们。
    #[allow(clippy::too_many_arguments)]
    fn group_copies(
        group: &IndexSet<i32>,
        sources: &[i32],
        assigned_at: &IndexMap<
            i32,
            Vec<(i32, usize, Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        >,
        method: &SemanticMethod,
        successors: &IndexMap<i32, Vec<i32>>,
        ctor_block: i32,
        ctor_index: usize,
    ) -> Option<Vec<(i32, usize)>> {
        let mut copies: Vec<(i32, usize)> = Vec::new();
        for member in group {
            let member_arms = assigned_at.get(member).cloned().unwrap_or_default();
            if member_arms.len() != sources.len()
                || member_arms.iter().any(|(_, _, _, arm_value)| {
                    !matches!(&arm_value.kind, SemanticExpressionKind::Local { id, .. } if sources.contains(id))
                })
            {
                return None;
            }
            for (arm_block, arm_index, _, _) in &member_arms {
                if Self::local_used_between(
                    method,
                    successors,
                    *arm_block,
                    *arm_index as i32,
                    ctor_block,
                    ctor_index as i32,
                    *member,
                ) {
                    return None;
                }
                copies.push((*arm_block, *arm_index));
            }
        }
        Some(copies)
    }

    /// 分配点之后、.ctor 之前，这块内存有没有被别的语句碰过。
    fn local_used_between(
        method: &SemanticMethod,
        successors: &IndexMap<i32, Vec<i32>>,
        allocation_block_id: i32,
        allocation_index: i32,
        ctor_block_id: i32,
        ctor_index: i32,
        local_id: i32,
    ) -> bool {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let Some(allocation_block) = blocks.get(&allocation_block_id) else {
            return true;
        };
        let Some(ctor_block) = blocks.get(&ctor_block_id) else {
            return true;
        };
        for index in (allocation_index + 1) as usize..allocation_block.statements.len() {
            if Self::mentions(&allocation_block.statements[index], local_id) {
                return true;
            }
        }
        for index in 0..(ctor_index as usize).min(ctor_block.statements.len()) {
            if Self::mentions(&ctor_block.statements[index], local_id) {
                return true;
            }
        }
        let mut visited: IndexSet<i32> = IndexSet::new();
        visited.insert(allocation_block_id);
        visited.insert(ctor_block_id);
        let mut pending: Vec<i32> = successors
            .get(&allocation_block_id)
            .cloned()
            .unwrap_or_default();
        while let Some(current) = pending.pop() {
            if !visited.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            if block
                .statements
                .iter()
                .any(|statement| Self::mentions(statement, local_id))
            {
                return true;
            }
            for next in successors.get(&current).cloned().unwrap_or_default() {
                pending.push(next);
            }
        }
        false
    }

    fn mentions(statement: &SemanticStatement, local_id: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
    }

    fn ctor_owner(value: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &value.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } if method.name.as_ref() == ".ctor" => Some(method.declaring_type.clone()),
            _ => None,
        }
    }

    /// 拷贝构造 `new List<T>(existing)`：定义名只有 `List`1` 时用实参上的实例化类型补齐。
    fn refine(
        ty: &TypeKey,
        arguments: &[SemanticExpression],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> TypeKey {
        if ty.is_constructed() || arguments.is_empty() {
            return ty.clone();
        }
        for argument in arguments {
            let current = Self::unwrap(&Arc::new(argument.clone()), assignments);
            if let TypeConstraint::ManagedReference {
                ty: Some(source), ..
            } = &current.ty
                && source.is_constructed()
                && TypeKey::same_definition(source, ty)
            {
                return source.clone();
            }
        }
        ty.clone()
    }

    /// 构造出来的值的类型：metadata 说是值类型时是 ManagedValue，否则 ManagedReference。
    fn created_type(
        ty: &TypeKey,
        evidence: &khymics_core::evidence::EvidenceSet,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if fields.is_some_and(|f| f.is_value_type(ty, None) == Some(true)) {
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(ty.clone()),
                evidence: evidence.clone(),
            }
        }
    }

    /// MethodInfo 槽的语义是 usage 名：剥掉指针子树（页、位移、已 load 的局部）。
    fn usage_only(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
        } = &current.kind
            && name.starts_with(METADATA_METHOD_PREFIX)
            && !arguments.is_empty()
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            });
        }
        // 顺着局部代入进来的必须是纯表达式。
        if Self::is_pure_inlinable(&current) {
            current
        } else {
            expression.clone()
        }
    }

    fn is_pure_inlinable(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. } => false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.starts_with("metadata.")
                        || name.starts_with("got.")
                        || name.starts_with("load.")
                        || name.starts_with("ptr.")
                        || name.starts_with("arm64.")
                        || name.starts_with("runtime.")
                        || name.starts_with("typeof")
                }
                _ => true,
            })
    }

    fn try_match_ctor(
        value: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        resolver: Option<&dyn INamedMethodResolver>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
        Arc<[TypeConstraint]>,
    )> {
        match &value.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver: Some(receiver),
                arguments,
                parameter_types,
                ..
            } => {
                let name = method
                    .as_ref()
                    .map(|m| m.name.to_string())
                    .unwrap_or_else(|| display_name.to_string());
                if Self::is_ctor_name(&name) {
                    Some((
                        receiver.clone(),
                        arguments.to_vec(),
                        parameter_types.clone(),
                    ))
                } else {
                    None
                }
            }
            // NOTE(port): C# 的 `Operation: null` 在 Rust core 无 operation 字段，
            // 已绑到别的运行时帮手的 call.unknown 在这里按名字放行（见文件头）。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect") => {
                let has_method_info = Self::try_find_method_info(arguments, assignments);
                let has_method_group = Self::try_find_delegate_method_group(arguments, assignments);

                if let Some((method_index, usage)) = &has_method_info
                    && !usage.contains("::.ctor")
                    && Self::is_delegate_construction(arguments, *method_index, assignments, usage)
                {
                    return Self::bind_delegate_ctor(arguments, *method_index, assignments);
                }
                if let Some((group_index, group_usage)) = &has_method_group
                    && Self::is_delegate_construction(
                        arguments,
                        *group_index,
                        assignments,
                        group_usage,
                    )
                {
                    return Self::bind_delegate_ctor(arguments, *group_index, assignments);
                }
                if let Some(matched) =
                    Self::try_match_indirect_delegate_ctor(arguments, assignments)
                {
                    let (receiver, user_arguments) = matched;
                    return Some((
                        receiver,
                        user_arguments,
                        Arc::from(Vec::<TypeConstraint>::new()),
                    ));
                }
                if let Some((_, usage)) = &has_method_info
                    && !usage.contains("::.ctor")
                {
                    return None;
                }
                // 目标从寄存器里来的调用（blr，虚分派还没解出）不是构造：构造是直接调用。
                if name.as_ref() == "call.indirect" && has_method_info.is_none() {
                    return None;
                }
                let (prefix, _method_index) = match &has_method_info {
                    Some((index, _)) => (&arguments[..*index], *index),
                    None => (arguments.as_ref(), 0),
                };
                if prefix.is_empty() {
                    return None;
                }
                // new T(args) 不依赖具体重载：对得上任意一个同 arity 的 .ctor 即可。
                if let (Some((_, usage)), Some(resolver)) = (&has_method_info, resolver) {
                    let ctors: Vec<_> = resolver
                        .resolve_named_methods(usage)
                        .into_iter()
                        .filter(|candidate| candidate.name.as_ref() == ".ctor")
                        .collect();
                    if !ctors.is_empty()
                        && ctors
                            .iter()
                            .all(|candidate| prefix.len() as i32 != candidate.parameter_count + 1)
                    {
                        return None;
                    }
                }
                let receiver = Arc::new(prefix[0].clone());
                let user_arguments: Vec<SemanticExpression> = prefix[1..].to_vec();
                if user_arguments
                    .iter()
                    .all(|argument| !Self::is_metadata_usage(argument))
                {
                    Some((
                        receiver,
                        user_arguments,
                        Arc::from(Vec::<TypeConstraint>::new()),
                    ))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn is_ctor_name(name: &str) -> bool {
        name == ".ctor" || (name.len() > 5 && name.ends_with(".ctor"))
    }

    fn try_find_method_info(
        arguments: &[SemanticExpression],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(usize, String)> {
        for i in (0..arguments.len()).rev() {
            let current = Self::unwrap(&Arc::new(arguments[i].clone()), assignments);
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && name.starts_with(METADATA_METHOD_PREFIX)
            {
                let usage_name = name.to_string();
                let mut index = i;
                while index > 0 {
                    let previous =
                        Self::unwrap(&Arc::new(arguments[index - 1].clone()), assignments);
                    if matches!(&previous.kind, SemanticExpressionKind::RuntimeIntrinsic { name: prev_name, .. } if prev_name.as_ref() == usage_name)
                    {
                        index -= 1;
                    } else {
                        break;
                    }
                }
                return Some((index, usage_name));
            }
        }
        None
    }

    /// 委托目标已经是方法组字段 / 具名调用，没有 `metadata.method:`。
    fn try_find_delegate_method_group(
        arguments: &[SemanticExpression],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(usize, String)> {
        for i in (0..arguments.len()).rev() {
            if Self::is_ctor_function_pointer(&Arc::new(arguments[i].clone()), assignments) {
                continue;
            }
            if let Some(name) =
                Self::try_closure_method_name(&Arc::new(arguments[i].clone()), assignments)
            {
                return Some((i, name));
            }
        }
        None
    }

    fn try_closure_method_name(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<String> {
        let current = Self::unwrap(expression, assignments);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with(METADATA_METHOD_PREFIX)
                    && Self::is_compiler_generated_method(name) =>
            {
                Some(name.to_string())
            }
            SemanticExpressionKind::Field { key, .. }
                if CompilerGeneratedNames::is_closure_method_name(Some(&key.name)) =>
            {
                Some(key.name.to_string())
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                ..
            } => {
                let name = method
                    .as_ref()
                    .map(|m| m.name.to_string())
                    .unwrap_or_else(|| display_name.to_string());
                if CompilerGeneratedNames::is_closure_method_name(Some(&name)) {
                    Some(name)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn bind_delegate_ctor(
        arguments: &[SemanticExpression],
        method_index: usize,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
        Arc<[TypeConstraint]>,
    )> {
        let allocated = &arguments[..method_index];
        if allocated.is_empty() {
            return None;
        }
        let receiver = Arc::new(allocated[0].clone());
        let target = if allocated.len() >= 2 {
            Arc::new(allocated[1].clone())
        } else {
            receiver.clone()
        };
        let method_arg = Self::usage_only(&Arc::new(arguments[method_index].clone()), assignments);
        Some((
            receiver,
            vec![
                SemanticExpression::clone(&*target),
                SemanticExpression::clone(&*method_arg),
            ],
            Arc::from(Vec::<TypeConstraint>::new()),
        ))
    }

    /// `call.indirect(obj, target, method, Delegate._ctor, load(ctor))`。
    fn try_match_indirect_delegate_ctor(
        arguments: &[SemanticExpression],
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Vec<SemanticExpression>)> {
        if arguments.len() < 3 {
            return None;
        }
        let ty = Self::type_of_unknown_new(&Arc::new(arguments[0].clone()), assignments, true)?;
        if !DelegateTypes::is_delegate(&ty, None) {
            return None;
        }
        let mut end = arguments.len();
        while end > 2
            && Self::is_ctor_function_pointer(&Arc::new(arguments[end - 1].clone()), assignments)
        {
            end -= 1;
        }
        if end == arguments.len() || end < 2 {
            return None;
        }
        let users = &arguments[1..end];
        if users.is_empty() {
            return None;
        }
        let user_arguments: Vec<SemanticExpression> = if users.len() >= 2 {
            vec![
                (*Self::usage_only(&Arc::new(users[0].clone()), assignments)).clone(),
                (*Self::usage_only(&Arc::new(users[1].clone()), assignments)).clone(),
            ]
        } else {
            vec![(*Self::usage_only(&Arc::new(users[0].clone()), assignments)).clone()]
        };
        Some((Arc::new(arguments[0].clone()), user_arguments))
    }

    fn is_ctor_function_pointer(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = Self::unwrap(expression, assignments);
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty() =>
                {
                    current = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
                }
                _ => break,
            }
        }
        match &current.kind {
            SemanticExpressionKind::Field { key, .. } => Self::is_ctor_field_name(&key.name),
            SemanticExpressionKind::Call {
                method,
                display_name,
                ..
            } => {
                let name = method
                    .as_ref()
                    .map(|m| m.name.to_string())
                    .unwrap_or_else(|| display_name.to_string());
                Self::is_ctor_name(&name)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.contains("::.ctor") || Self::is_ctor_field_name(name)
            }
            _ => false,
        }
    }

    fn is_ctor_field_name(name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        matches!(simple, ".ctor" | "_ctor" | "ctor")
            || name.ends_with(".ctor")
            || name.ends_with("._ctor")
    }

    fn is_delegate_construction(
        arguments: &[SemanticExpression],
        method_index: usize,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        usage: &str,
    ) -> bool {
        if Self::is_compiler_generated_method(usage) {
            return true;
        }
        method_index >= 1
            && Self::type_of_unknown_new(&Arc::new(arguments[0].clone()), assignments, true)
                .is_some_and(|ty| DelegateTypes::is_delegate(&ty, None))
    }

    fn is_compiler_generated_method(usage: &str) -> bool {
        usage.contains("b__") || usage.contains("<>c")
    }

    fn is_metadata_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.") || name.starts_with("got."))
    }

    pub(crate) fn single_assignments(
        method: &SemanticMethod,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1)
            .collect()
    }

    /// klass 局部在几条路上各赋过一次，都是同一个类：它就是这个类，object_new 吃的还是它。
    pub(crate) fn add_agreed_type_literals(
        method: &SemanticMethod,
        assignments: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let mut groups: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                groups.entry(*id).or_default().push(value.clone());
            }
        }
        for (local_id, values) in groups {
            if values.len() <= 1 || assignments.contains_key(&local_id) {
                continue;
            }
            let literals: Vec<Arc<SemanticExpression>> = values
                .iter()
                .map(|value| Self::unwrap(value, assignments))
                .collect();
            let first_name = match &literals[0].kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                _ => continue,
            };
            if !first_name.starts_with(METADATA_TYPE_PREFIX) {
                continue;
            }
            let all_same = literals.iter().all(|literal| {
                matches!(&literal.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name == &first_name)
            });
            if all_same {
                assignments.insert(local_id, literals[0].clone());
            }
        }
    }

    pub(crate) fn is_bare_object_new(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "call.unknown" | "object_new") && arguments.is_empty())
    }

    /// 基元和数组都不是用构造函数造出来的。
    pub(crate) fn is_not_constructible(ty: &TypeKey) -> bool {
        khymics_core::ir::ManagedArrayType::rank_of_name(&ty.name) >= 1
            || (ty.namespace.as_ref() == "System"
                && matches!(
                    ty.name.as_ref(),
                    "Boolean"
                        | "Byte"
                        | "SByte"
                        | "Char"
                        | "Int16"
                        | "UInt16"
                        | "Int32"
                        | "UInt32"
                        | "Int64"
                        | "UInt64"
                        | "Single"
                        | "Double"
                        | "IntPtr"
                        | "UIntPtr"
                        | "Void"
                ))
    }
}
// ---- 以下为 Apply 主循环（C# 42–310）与四条尾巴 ----
// TryFindAllocation 878–915、TryFoldInlined 1158–1201、FindCtor 1203–1278、
// ForkedCtors 551–647、LocalUsedBetween 668–722（已落地）、CopiesBeforeCtor 733–770、
// UsedBeforeCtor 772–782、AssignedBetween 784–876、OverwrittenBeforeRead 1309–1372、
// UsedAsObject 1374–1409、NamesConstructor 1415–1441、LocalReadElsewhere 1443–1467、
// HasUnresolvedCtorUsage 1473–1515、LocalUsedAsFloat 1522–1587、
// StripMethodInfoChildren 2231–2305、DropStaleObjectNewWrites 2379–2484、
// RewriteClosedCollectionWrites 2490–2595、ReplaceLeftoverObjectNewUses 2604–2764、
// DropUnreadConstructedAllocations 2771–2837。Operation 门控无 Rust 字段，
// 按家族惯例只保留名字判据（见 try_match_ctor / type_of_unknown_new 既有 NOTE）。

fn statement_value(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
        SemanticStatementKind::Expression { value } => Some(value.clone()),
        SemanticStatementKind::Return { value: Some(value) } => Some(value.clone()),
        _ => None,
    }
}

fn is_local(
    expression: &Arc<SemanticExpression>,
    local_id: i32,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut current = expression.clone();
    for _depth in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return false;
        };
        if *id == local_id {
            return true;
        }
        let Some(definition) = assignments.get(id) else {
            return false;
        };
        if !matches!(definition.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        current = definition.clone();
    }
    false
}

fn is_local_plain(expression: &SemanticExpression, local_id: i32) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Local { id, .. } if id == local_id)
}

fn is_local_arc(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
}

fn refers_to_local(expression: &SemanticExpression, local_id: i32) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        || matches!(&expression.kind, SemanticExpressionKind::Unary { operand, .. }
                if matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
}

fn inline_arguments(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Vec<SemanticExpression> {
    let current = AllocationCtorFolding::unwrap(expression, assignments);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return Vec::new();
    };
    if name.as_ref() != "call.unknown" || arguments.len() <= 1 {
        return Vec::new();
    }
    let mut result: Vec<SemanticExpression> = Vec::new();
    for argument in arguments.iter().skip(1) {
        if AllocationCtorFolding::is_metadata_usage(argument) {
            continue;
        }
        if matches!(
            AllocationCtorFolding::unwrap(&Arc::new(argument.clone()), assignments).kind,
            SemanticExpressionKind::Unknown { .. }
        ) {
            continue;
        }
        result.push(argument.clone());
    }
    result
}

fn try_find_allocation(
    statement: &SemanticStatement,
    method: &SemanticMethod,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    resolver: Option<&dyn INamedMethodResolver>,
) -> Option<Allocation> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    if let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        ..
    } = &value.kind
        && arguments.is_empty()
    {
        return Some(Allocation {
            local_id: *id,
            target: target.clone(),
            ty: object_type.clone(),
            arguments: Vec::new(),
            evidence: statement.evidence.clone(),
        });
    }
    if let Some(ty) = AllocationCtorFolding::type_of_unknown_new(value, assignments, true) {
        return Some(Allocation {
            local_id: *id,
            target: target.clone(),
            ty,
            arguments: inline_arguments(value, assignments),
            evidence: statement.evidence.clone(),
        });
    }
    if AllocationCtorFolding::is_bare_object_new(&value)
        && let Some(inferred) = infer_allocated_type(method, *id, assignments, resolver)
    {
        return Some(Allocation {
            local_id: *id,
            target: target.clone(),
            ty: inferred,
            arguments: Vec::new(),
            evidence: statement.evidence.clone(),
        });
    }
    None
}

fn infer_allocated_type(
    method: &SemanticMethod,
    local_id: i32,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    resolver: Option<&dyn INamedMethodResolver>,
) -> Option<TypeKey> {
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let Some(value) = statement_value(statement) else {
                continue;
            };
            let Some((receiver, arguments, _)) =
                AllocationCtorFolding::try_match_ctor(&value, assignments, resolver)
            else {
                continue;
            };
            if !is_local(&receiver, local_id, assignments) {
                continue;
            }
            if is_delegate_ctor_arguments(&arguments, assignments)
                && let Some(delegate_type) =
                    infer_delegate_type(method, local_id, assignments, resolver)
            {
                return Some(delegate_type);
            }
            if arguments.len() == 1
                && let Some(element) = try_sz_array_element(&arguments[0].ty)
                && has_enumerator_use(method, local_id, assignments)
            {
                return Some(TypeKey::with_generic_arguments(
                    "mscorlib.dll",
                    "System.Collections.Generic",
                    "List`1",
                    Arc::from(vec![element]),
                ));
            }
        }
    }
    None
}

fn is_delegate_ctor_arguments(
    arguments: &[SemanticExpression],
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    arguments.len() >= 2
        && (AllocationCtorFolding::try_find_method_info(arguments, assignments).is_some()
            || AllocationCtorFolding::try_find_delegate_method_group(arguments, assignments)
                .is_some())
}

fn infer_delegate_type(
    method: &SemanticMethod,
    local_id: i32,
    _assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    resolver: Option<&dyn INamedMethodResolver>,
) -> Option<TypeKey> {
    let mut found: Option<TypeKey> = None;
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                method: call_method,
                ..
            } = &expression.kind
            else {
                continue;
            };
            if arguments.is_empty() {
                continue;
            }
            for (index, argument) in arguments.iter().enumerate() {
                if !is_local_plain(argument, local_id) {
                    continue;
                }
                let Some(ty) = delegate_parameter_type(
                    expression.as_ref(),
                    index,
                    parameter_types,
                    call_method.as_ref(),
                    resolver,
                ) else {
                    continue;
                };
                if found
                    .as_ref()
                    .is_some_and(|existing| !TypeKey::same_definition(existing, &ty))
                {
                    return None;
                }
                found = Some(ty);
            }
        }
    }
    found
}

fn delegate_parameter_type(
    _call: &SemanticExpression,
    index: usize,
    parameter_types: &Arc<[TypeConstraint]>,
    method: Option<&khymics_core::model::MethodKey>,
    resolver: Option<&dyn INamedMethodResolver>,
) -> Option<TypeKey> {
    if !parameter_types.is_empty()
        && index < parameter_types.len()
        && let Some(declared) = delegate_type_key(&parameter_types[index])
    {
        return Some(declared);
    }
    let method = method?;
    let resolver = resolver?;
    let usage = if method.declaring_type.assembly.is_empty() {
        format!(
            "metadata.method::{}::{}",
            format_type_full_name(&method.declaring_type),
            method.name
        )
    } else {
        format!(
            "metadata.method:{}:{}::{}",
            method.declaring_type.assembly,
            format_type_full_name(&method.declaring_type),
            method.name
        )
    };
    for candidate in resolver.resolve_named_methods(&usage) {
        if candidate.parameter_types.is_empty() || index >= candidate.parameter_types.len() {
            continue;
        }
        if let Some(ty) = delegate_type_key(&candidate.parameter_types[index]) {
            return Some(ty);
        }
    }
    None
}

fn delegate_type_key(ty: &TypeConstraint) -> Option<TypeKey> {
    if let TypeConstraint::ManagedReference { ty: Some(key), .. } = ty
        && DelegateTypes::is_delegate(key, None)
    {
        Some(key.clone())
    } else {
        None
    }
}

fn format_type_full_name(ty: &TypeKey) -> String {
    if ty.namespace.is_empty() {
        ty.name.to_string()
    } else {
        format!("{}.{}", ty.namespace, ty.name)
    }
}

fn try_sz_array_element(ty: &TypeConstraint) -> Option<TypeKey> {
    let TypeConstraint::ManagedReference {
        ty: Some(array), ..
    } = ty
    else {
        return None;
    };
    if !array.name.ends_with("[]") || array.name.len() <= 2 {
        return None;
    }
    let mut element = array.clone();
    element.name = Arc::from(&array.name[..array.name.len() - 2]);
    Some(element)
}

fn has_enumerator_use(
    method: &SemanticMethod,
    local_id: i32,
    _assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            let SemanticExpressionKind::Call {
                method: call_method,
                display_name,
                receiver: Some(receiver),
                ..
            } = &expression.kind
            else {
                continue;
            };
            let name = call_method
                .as_ref()
                .map(|m| m.name.to_string())
                .unwrap_or_else(|| display_name.to_string());
            if name == "GetEnumerator" && is_local_arc(receiver, local_id) {
                return true;
            }
        }
    }
    false
}

fn try_fold_inlined(
    statement: &SemanticStatement,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    resolver: Option<&dyn INamedMethodResolver>,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> Option<SemanticStatement> {
    let value = statement_value(statement)?;
    if matches!(
        statement.kind,
        SemanticStatementKind::Return { value: None }
    ) {
        return None;
    }
    let (receiver, arguments, parameter_types) =
        AllocationCtorFolding::try_match_ctor(&value, assignments, resolver)?;
    let ty = AllocationCtorFolding::type_of_unknown_new(&receiver, assignments, false)?;
    let ty = AllocationCtorFolding::refine(&ty, &arguments, assignments);
    let created = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: ty.clone(),
            arguments: Arc::from(arguments),
            parameter_types: parameter_types.clone(),
            members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
            collection_items: Arc::from(Vec::<khymics_core::ir::CollectionInitializerItem>::new()),
        },
        ty: AllocationCtorFolding::created_type(&ty, &value.evidence, fields),
        evidence: value.evidence.clone(),
    });
    Some(match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: created,
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { .. } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(created),
            },
            evidence: statement.evidence.clone(),
        },
        _ => SemanticStatement {
            kind: SemanticStatementKind::Expression { value: created },
            evidence: statement.evidence.clone(),
        },
    })
}

fn find_ctor(
    method: &SemanticMethod,
    allocated_id: i32,
    allocated_type: &TypeKey,
    resolver: Option<&dyn INamedMethodResolver>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    taken: &IndexSet<(i32, usize)>,
    allocation_block_id: i32,
    allocation_index: usize,
) -> Option<CtorSite> {
    let mut later_in_block: Option<CtorSite> = None;
    let mut anywhere: Option<CtorSite> = None;
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if taken.contains(&(block.id, index)) {
                continue;
            }
            let Some(value) = statement_value(statement) else {
                continue;
            };
            let Some((receiver, arguments, parameter_types)) =
                AllocationCtorFolding::try_match_ctor(&value, assignments, resolver)
            else {
                continue;
            };
            if !is_local(&receiver, allocated_id, assignments) {
                continue;
            }
            if let Some(owner) = AllocationCtorFolding::ctor_owner(&value)
                && !allocated_type.name.is_empty()
                && !TypeKey::same_definition(&owner, allocated_type)
            {
                continue;
            }
            if let SemanticStatementKind::Assign {
                target: result_target,
                ..
            } = &statement.kind
                && let SemanticExpressionKind::Local { id: result_id, .. } = &result_target.kind
                && !names_constructor(&value, assignments)
                && local_read_elsewhere(method, *result_id, block.id, index)
            {
                continue;
            }
            let site = CtorSite {
                block_id: block.id,
                statement_index: index,
                arguments,
                evidence: value.evidence.clone(),
                parameter_types,
            };
            if anywhere.is_none() {
                anywhere = Some(site.clone());
            }
            if block.id == allocation_block_id
                && index > allocation_index
                && later_in_block.is_none()
            {
                later_in_block = Some(site);
            }
        }
    }
    later_in_block.or(anywhere)
}

fn forked_ctors(
    method: &SemanticMethod,
    successors: &IndexMap<i32, Vec<i32>>,
    allocation: &Allocation,
    first: &CtorSite,
    resolver: Option<&dyn INamedMethodResolver>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    removed: &IndexSet<(i32, usize)>,
    allocation_block_id: i32,
    allocation_index: usize,
) -> Option<Vec<CtorSite>> {
    let mut taken: IndexSet<(i32, usize)> = removed.clone();
    taken.insert((first.block_id, first.statement_index));
    let mut sites: Vec<CtorSite> = vec![first.clone()];
    while let Some(next) = find_ctor(
        method,
        allocation.local_id,
        &allocation.ty,
        resolver,
        assignments,
        &taken,
        allocation_block_id,
        allocation_index,
    ) {
        taken.insert((next.block_id, next.statement_index));
        sites.push(next);
    }
    if sites.len() < 2
        || sites
            .iter()
            .any(|site| site.block_id == allocation_block_id)
    {
        return None;
    }
    let mut site_blocks_set: IndexSet<i32> = IndexSet::new();
    for site in &sites {
        if !site_blocks_set.insert(site.block_id) {
            return None;
        }
    }
    let site_blocks: IndexMap<i32, usize> = sites
        .iter()
        .map(|site| (site.block_id, site.statement_index))
        .collect();
    for site in &sites {
        let mut reached: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = successors.get(&site.block_id).cloned().unwrap_or_default();
        while let Some(current) = pending.pop() {
            if !reached.insert(current) {
                continue;
            }
            if current == allocation_block_id {
                continue;
            }
            if current != site.block_id && site_blocks.contains_key(&current) {
                return None;
            }
            for next in successors.get(&current).cloned().unwrap_or_default() {
                pending.push(next);
            }
        }
    }
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let allocation_block = blocks.get(&allocation_block_id)?;
    for statement in allocation_block
        .statements
        .iter()
        .skip(allocation_index + 1)
    {
        if AllocationCtorFolding::mentions(statement, allocation.local_id) {
            return None;
        }
    }
    let mut visited: IndexSet<i32> = IndexSet::new();
    visited.insert(allocation_block_id);
    let mut waiting: Vec<i32> = successors
        .get(&allocation_block_id)
        .cloned()
        .unwrap_or_default();
    while let Some(current) = waiting.pop() {
        if !visited.insert(current) {
            continue;
        }
        let Some(visiting) = blocks.get(&current) else {
            continue;
        };
        let stop = site_blocks
            .get(&current)
            .copied()
            .unwrap_or(visiting.statements.len());
        for statement in visiting.statements.iter().take(stop) {
            if AllocationCtorFolding::mentions(statement, allocation.local_id) {
                return None;
            }
        }
        if !site_blocks.contains_key(&current) {
            for next in successors.get(&current).cloned().unwrap_or_default() {
                waiting.push(next);
            }
        }
    }
    Some(sites)
}

fn copies_before_ctor(
    method: &SemanticMethod,
    successors: &IndexMap<i32, Vec<i32>>,
    allocation_block_id: i32,
    allocation_index: usize,
    ctor_block_id: i32,
    ctor_index: usize,
    local_id: i32,
) -> Option<Vec<(usize, SemanticStatement)>> {
    if allocation_block_id == ctor_block_id
        || AllocationCtorFolding::local_used_between(
            method,
            successors,
            allocation_block_id,
            allocation_index as i32,
            ctor_block_id,
            0,
            local_id,
        )
    {
        return None;
    }
    let ctor_block = method.blocks.iter().find(|b| b.id == ctor_block_id)?;
    let mut copies: Vec<(usize, SemanticStatement)> = Vec::new();
    let mut targets: IndexSet<i32> = IndexSet::new();
    for (index, statement) in ctor_block.statements.iter().enumerate().take(ctor_index) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            && let SemanticExpressionKind::Local { id: from, .. } = &value.kind
            && *from == local_id
            && *target_id != local_id
        {
            copies.push((index, statement.clone()));
            targets.insert(*target_id);
            continue;
        }
        if AllocationCtorFolding::mentions(statement, local_id)
            || targets
                .iter()
                .any(|target| AllocationCtorFolding::mentions(statement, *target))
        {
            return None;
        }
    }
    if copies.is_empty() {
        None
    } else {
        Some(copies)
    }
}

fn used_before_ctor(
    method: &SemanticMethod,
    successors: &IndexMap<i32, Vec<i32>>,
    allocation_block_id: i32,
    allocation_index: usize,
    ctor_block_id: i32,
    ctor_index: usize,
    local_id: i32,
) -> bool {
    if allocation_block_id == ctor_block_id && ctor_index > allocation_index {
        let block = method
            .blocks
            .iter()
            .find(|b| b.id == ctor_block_id)
            .expect("ctor block exists");
        block.statements[(allocation_index + 1)..ctor_index]
            .iter()
            .any(|statement| AllocationCtorFolding::mentions(statement, local_id))
    } else {
        AllocationCtorFolding::local_used_between(
            method,
            successors,
            allocation_block_id,
            allocation_index as i32,
            ctor_block_id,
            ctor_index as i32,
            local_id,
        )
    }
}

fn assigned_between(
    method: &SemanticMethod,
    successors: &IndexMap<i32, Vec<i32>>,
    allocation_block_id: i32,
    allocation_index: usize,
    ctor_block_id: i32,
    ctor_index: usize,
    arguments: &[SemanticExpression],
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut read: IndexSet<i32> = IndexSet::new();
    for argument in arguments {
        for local in SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))) {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            read.insert(*id);
            if let Some(def) = assignments.get(id) {
                for base in SemanticExpressionWalk::all(Some(def)) {
                    if let SemanticExpressionKind::Local { id: base_id, .. } = &base.kind {
                        read.insert(*base_id);
                    }
                }
            }
        }
    }
    if read.is_empty() {
        return false;
    }
    let mentions_read = |expr: &Arc<SemanticExpression>| -> bool {
        SemanticExpressionWalk::all(Some(expr))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
    };
    let assigns = |statement: &SemanticStatement| -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => read.contains(id),
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. } => mentions_read(target),
                _ => false,
            },
            SemanticStatementKind::StoreIntrinsic { .. } => {
                store_destination_mentions(statement, &read)
            }
            // C# arm also lists `Assign { value, .. }` here, but `Assign` is already
            // matched above, so Rust proves that alternative unreachable (removed).
            SemanticStatementKind::Expression { value } => {
                matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "call.memcpy" | "call.memset")
                            && !arguments.is_empty()
                            && mentions_read(&Arc::new(arguments[0].clone())))
            }
            _ => false,
        }
    };
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let Some(allocation_block) = blocks.get(&allocation_block_id) else {
        return false;
    };
    let Some(ctor_block) = blocks.get(&ctor_block_id) else {
        return false;
    };
    if allocation_block_id == ctor_block_id && ctor_index > allocation_index {
        return allocation_block.statements[(allocation_index + 1)..ctor_index]
            .iter()
            .any(|statement| assigns(statement));
    }
    if allocation_block.statements[(allocation_index + 1)..]
        .iter()
        .any(|statement| assigns(statement))
        || ctor_block.statements[..ctor_index]
            .iter()
            .any(|statement| assigns(statement))
    {
        return true;
    }
    let mut visited: IndexSet<i32> = IndexSet::new();
    visited.insert(allocation_block_id);
    visited.insert(ctor_block_id);
    let mut pending: Vec<i32> = successors
        .get(&allocation_block_id)
        .cloned()
        .unwrap_or_default();
    while let Some(current) = pending.pop() {
        if !visited.insert(current) {
            continue;
        }
        let Some(block) = blocks.get(&current) else {
            continue;
        };
        if block.statements.iter().any(|statement| assigns(statement)) {
            return true;
        }
        for next in successors.get(&current).cloned().unwrap_or_default() {
            pending.push(next);
        }
    }
    false
}

fn store_destination_mentions(store: &SemanticStatement, read: &IndexSet<i32>) -> bool {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &store.kind
    else {
        return false;
    };
    if arguments.len() < 2 {
        return false;
    }
    let dest_index = if name.as_ref() == "store.compound" && arguments.len() >= 3 {
        2
    } else {
        1
    };
    dest_index < arguments.len()
            && SemanticExpressionWalk::all(Some(&Arc::new(arguments[dest_index].clone())))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
}

fn overwritten_before_read(
    blocks: &IndexMap<i32, SemanticBlock>,
    successors: &IndexMap<i32, Vec<i32>>,
    block_id: i32,
    index: usize,
    local_id: i32,
) -> bool {
    let mut pending: Vec<(i32, usize)> = vec![(block_id, index + 1)];
    let mut seen: IndexSet<i32> = IndexSet::new();
    let mut budget: i32 = 4096;
    while let Some((current_block, from)) = pending.pop() {
        budget -= 1;
        if budget < 0 {
            return false;
        }
        let Some(current) = blocks.get(&current_block) else {
            return false;
        };
        let mut killed = false;
        for statement in current.statements.iter().skip(from) {
            let reads_local = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        let target_is_local_same = matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id);
                        SemanticExpressionWalk::all(Some(value))
                            .iter()
                            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                            || (!target_is_local_same
                                && SemanticExpressionWalk::all(Some(target))
                                    .iter()
                                    .skip(1)
                                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)))
                    }
                    _ => SemanticExpressionWalk::all_statement(statement)
                        .iter()
                        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)),
                };
            if reads_local {
                return false;
            }
            killed = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id));
            if killed {
                break;
            }
        }
        for handler in current.exception_successors.iter() {
            if seen.insert(*handler) {
                pending.push((*handler, 0));
            }
        }
        if killed {
            continue;
        }
        let succs = successors.get(&current_block).cloned().unwrap_or_default();
        if succs.is_empty() {
            return false;
        }
        for next in succs {
            if seen.insert(next) {
                pending.push((next, 0));
            }
        }
    }
    true
}

fn used_as_object(method: &SemanticMethod, local_id: i32) -> bool {
    for block in &method.blocks {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Return {
                    value: Some(returned),
                    ..
                } if refers_to_local(returned, local_id) => {
                    return true;
                }
                SemanticStatementKind::StoreIntrinsic { arguments, .. }
                    if !arguments.is_empty() && refers_to_local(&arguments[0], local_id) =>
                {
                    return true;
                }
                SemanticStatementKind::Assign { target, value }
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && refers_to_local(value, local_id) =>
                {
                    return true;
                }
                _ => {}
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        arguments,
                        ..
                    } if refers_to_local(receiver, local_id)
                        || arguments.iter().any(|arg| refers_to_local(arg, local_id)) =>
                    {
                        return true;
                    }
                    SemanticExpressionKind::NewObject { arguments, .. }
                        if arguments.iter().any(|arg| refers_to_local(arg, local_id)) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn names_constructor(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    match &value.kind {
        SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } => {
            let name = method
                .as_ref()
                .map(|m| m.name.to_string())
                .unwrap_or_else(|| display_name.to_string());
            AllocationCtorFolding::is_ctor_name(&name)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            (AllocationCtorFolding::try_find_method_info(arguments, assignments)
                .is_some_and(|(_, usage)| usage.contains("::.ctor")))
                || has_ctor_function_pointer(arguments, assignments)
        }
        _ => false,
    }
}

fn has_ctor_function_pointer(
    arguments: &[SemanticExpression],
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    arguments.iter().any(|arg| {
        AllocationCtorFolding::is_ctor_function_pointer(&Arc::new(arg.clone()), assignments)
    })
}

fn local_read_elsewhere(
    method: &SemanticMethod,
    local_id: i32,
    block_id: i32,
    statement_index: usize,
) -> bool {
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if block.id == block_id && index == statement_index {
                continue;
            }
            let reads = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                SemanticStatementKind::Assign { target: _, .. } => {
                    let all = SemanticExpressionWalk::all_statement(statement);
                    all
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            if reads
                    .iter()
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                {
                    return true;
                }
        }
    }
    false
}

fn has_unresolved_ctor_usage(
    method: &SemanticMethod,
    allocated_id: i32,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    taken: &IndexSet<(i32, usize)>,
) -> bool {
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if taken.contains(&(block.id, index)) {
                continue;
            }
            let Some(value) = statement_value(statement) else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
                continue;
            }
            let Some((method_index, usage)) =
                AllocationCtorFolding::try_find_method_info(arguments, assignments)
            else {
                continue;
            };
            if !usage.contains("::.ctor") || method_index == 0 || arguments.is_empty() {
                continue;
            }
            if is_local(&Arc::new(arguments[0].clone()), allocated_id, assignments) {
                return true;
            }
        }
    }
    false
}

fn local_used_as_float(method: &SemanticMethod, local_id: i32) -> bool {
    method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .any(|statement| statement_uses_local_as_float(statement, local_id))
}

fn statement_uses_local_as_float(statement: &SemanticStatement, local_id: i32) -> bool {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            uses_local_as_float(target, local_id) || uses_local_as_float(value, local_id)
        }
        SemanticStatementKind::Expression { value } => uses_local_as_float(value, local_id),
        SemanticStatementKind::Return { value: Some(value) } => {
            uses_local_as_float(value, local_id)
        }
        SemanticStatementKind::Throw { value, .. } => uses_local_as_float(value, local_id),
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            uses_local_as_float(condition, local_id)
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
            .iter()
            .any(|arg| uses_local_as_float(&Arc::new(arg.clone()), local_id)),
        _ => false,
    }
}

fn uses_local_as_float(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
        && (is_local_arc(left, local_id) || is_local_arc(right, local_id))
    {
        return true;
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "float_convert"
        && is_local_arc(operand, local_id)
    {
        return true;
    }
    match &expression.kind {
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            receiver
                .as_ref()
                .is_some_and(|r| uses_local_as_float(r, local_id))
                || arguments
                    .iter()
                    .any(|arg| uses_local_as_float(&Arc::new(arg.clone()), local_id))
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => uses_local_as_float(receiver, local_id),
        SemanticExpressionKind::Binary { left, right, .. } => {
            uses_local_as_float(left, local_id) || uses_local_as_float(right, local_id)
        }
        SemanticExpressionKind::Unary { operand, .. } => uses_local_as_float(operand, local_id),
        SemanticExpressionKind::NewObject { arguments, .. } => arguments
            .iter()
            .any(|arg| uses_local_as_float(&Arc::new(arg.clone()), local_id)),
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .any(|arg| uses_local_as_float(&Arc::new(arg.clone()), local_id)),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            uses_local_as_float(array, local_id)
                || uses_local_as_float(index, local_id)
                || second
                    .as_ref()
                    .is_some_and(|trailing| uses_local_as_float(trailing, local_id))
        }
        _ => false,
    }
}

fn constructed_assign(
    allocation: &Allocation,
    ctor: &CtorSite,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> SemanticStatement {
    let constructed = AllocationCtorFolding::refine(&allocation.ty, &ctor.arguments, assignments);
    let arguments: Vec<SemanticExpression> = ctor
        .arguments
        .iter()
        .map(|arg| {
            (*AllocationCtorFolding::usage_only(&Arc::new(arg.clone()), assignments)).clone()
        })
        .collect();
    SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: allocation.target.clone(),
            value: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: constructed.clone(),
                    arguments: Arc::from(arguments),
                    parameter_types: ctor.parameter_types.clone(),
                    members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                    collection_items: Arc::from(
                        Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                    ),
                },
                ty: AllocationCtorFolding::created_type(&constructed, &allocation.evidence, fields),
                evidence: allocation.evidence.clone(),
            }),
        },
        evidence: allocation.evidence.clone(),
    }
}

fn rewrite_method_info_children_expr(
    expression: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::NewObject { .. } = &expression.kind {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &expression.kind
        else {
            unreachable!()
        };
        let empty: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut changed = false;
        let mut next_args: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for argument in arguments.iter() {
            let next = AllocationCtorFolding::usage_only(&Arc::new(argument.clone()), &empty);
            changed |= !Arc::ptr_eq(&next, &Arc::new(argument.clone()));
            next_args.push((*next).clone());
        }
        if changed {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(next_args),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }
    }
    expression.clone()
}

fn strip_method_info_children(method: SemanticMethod) -> SemanticMethod {
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let next = match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    let new_value = rewrite_method_info_children_expr(value);
                    if Arc::ptr_eq(&new_value, value) {
                        statement.clone()
                    } else {
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: new_value,
                            },
                            evidence: statement.evidence.clone(),
                        }
                    }
                }
                SemanticStatementKind::Expression { value } => {
                    let new_value = rewrite_method_info_children_expr(value);
                    if Arc::ptr_eq(&new_value, value) {
                        statement.clone()
                    } else {
                        SemanticStatement {
                            kind: SemanticStatementKind::Expression { value: new_value },
                            evidence: statement.evidence.clone(),
                        }
                    }
                }
                SemanticStatementKind::Return { value: Some(value) } => {
                    let new_value = rewrite_method_info_children_expr(value);
                    if Arc::ptr_eq(&new_value, value) {
                        statement.clone()
                    } else {
                        SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(new_value),
                            },
                            evidence: statement.evidence.clone(),
                        }
                    }
                }
                _ => statement.clone(),
            };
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

fn drop_stale_object_new_writes(
    method: SemanticMethod,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> (SemanticMethod, i32) {
    let assignments = AllocationCtorFolding::single_assignments(&method);
    let mut rewritten_map: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut folded = 0i32;
    for block in method.blocks.clone() {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        let mut i = 0usize;
        while i < statements.len() {
            let (field_arc, value_arc) = match &statements[i].kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
                {
                    (target.clone(), value.clone())
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            let SemanticExpressionKind::Field { .. } = &field_arc.kind else {
                i += 1;
                continue;
            };
            let declared = declared_type(&field_arc, fields);
            let Some(allocated_type) =
                is_object_new_like(&value_arc, &assignments, declared.as_ref())
            else {
                i += 1;
                continue;
            };
            let later = find_later_field_assign(&statements, i, &field_arc);
            let later_created =
                later
                    .filter(|_| true)
                    .and_then(|index| match &statements[index].kind {
                        SemanticStatementKind::Assign { value, .. } => {
                            as_new_object(value, &assignments)
                        }
                        _ => None,
                    });
            let field_type = declared.clone();
            if let Some(matching) = &later_created
                && (field_type.is_none()
                    || same_closed_type(
                        &created_object_type(matching),
                        field_type.as_ref().unwrap(),
                    ))
            {
                statements.remove(i);
                folded += 1;
                changed = true;
                continue;
            }
            if let Some(sibling) = &later_created
                && let Some(same) = &field_type
                && same.is_constructed()
                && TypeKey::same_definition(&created_object_type(sibling), same)
                && !same_closed_type(&created_object_type(sibling), same)
            {
                let evidence = statements[i].evidence.clone();
                if let SemanticStatementKind::Assign { target, .. } = &statements[i].kind {
                    statements[i] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: constructed_new_object(
                                same.clone(),
                                created_arguments(sibling).to_vec(),
                                &evidence,
                            ),
                        },
                        evidence: evidence.clone(),
                    };
                }
                statements.remove(later.unwrap());
                folded += 1;
                changed = true;
                continue;
            }
            let Some(constructed) = &field_type else {
                i += 1;
                continue;
            };
            if !constructed.is_constructed() {
                i += 1;
                continue;
            }
            let bare_without_args = matches!(&value_arc.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.is_empty());
            if later.is_none()
                && !TypeKey::same_definition(&allocated_type, constructed)
                && !bare_without_args
            {
                i += 1;
                continue;
            }
            let arguments: Vec<SemanticExpression> = match &later_created {
                Some(reuse)
                    if TypeKey::same_definition(&created_object_type(reuse), constructed) =>
                {
                    created_arguments(reuse).to_vec()
                }
                _ => invented_field_ctor_arguments(&value_arc, &assignments),
            };
            let evidence = statements[i].evidence.clone();
            if let SemanticStatementKind::Assign { target, .. } = &statements[i].kind {
                statements[i] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: constructed_new_object(constructed.clone(), arguments, &evidence),
                    },
                    evidence: evidence.clone(),
                };
            }
            if let Some(later_index) = later {
                statements.remove(later_index);
            }
            folded += 1;
            changed = true;
            i += 1;
        }
        if changed {
            rewritten_map.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
    }
    let current = if folded == 0 {
        method.clone()
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten_map)
    };
    let (current, closed_folded) = rewrite_closed_collection_writes(current, fields);
    let (current, pruned_folded) = drop_unread_constructed_allocations(current);
    (current, folded + closed_folded + pruned_folded)
}

fn constructed_new_object(
    ty: TypeKey,
    arguments: Vec<SemanticExpression>,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: ty.clone(),
            arguments: Arc::from(arguments),
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
            collection_items: Arc::from(Vec::<khymics_core::ir::CollectionInitializerItem>::new()),
        },
        ty: TypeConstraint::ManagedReference {
            ty: Some(ty),
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    })
}

fn rewrite_closed_collection_writes(
    method: SemanticMethod,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> (SemanticMethod, i32) {
    let assignments = AllocationCtorFolding::single_assignments(&method);
    let mut mentions: IndexMap<i32, i32> = IndexMap::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *mentions.entry(*id).or_insert(0) += 1;
            }
        }
    }
    let mut rewritten_map: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut folded = 0i32;
    for block in method.blocks.clone() {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut changed = false;
        let mut i = 0usize;
        while i < statements.len() {
            let (field_arc, value_arc) = match &statements[i].kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
                {
                    (target.clone(), value.clone())
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            let Some(mut created) = as_new_object(&value_arc, &assignments) else {
                i += 1;
                continue;
            };
            let Some(field_type) = declared_type(&field_arc, fields) else {
                i += 1;
                continue;
            };
            if !field_type.is_constructed()
                || !TypeKey::same_definition(&created_object_type(&created), &field_type)
            {
                i += 1;
                continue;
            }
            if !same_closed_type(&created_object_type(&created), &field_type)
                && only_read_here(&value_arc, &assignments, &mentions)
            {
                let evidence = statements[i].evidence.clone();
                if let SemanticStatementKind::Assign { target, .. } = &statements[i].kind {
                    let mut new_value = constructed_new_object(
                        field_type.clone(),
                        created_arguments(&created).to_vec(),
                        &evidence,
                    );
                    // 带上原构造的 ParameterTypes（C# 2543）
                    if let SemanticExpressionKind::NewObject {
                        parameter_types, ..
                    } = &created.kind
                    {
                        let updated = SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: field_type.clone(),
                                arguments: Arc::from(created_arguments(&created).to_vec()),
                                parameter_types: parameter_types.clone(),
                                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            ty: (*new_value).ty.clone(),
                            evidence: evidence.clone(),
                        };
                        new_value = Arc::new(updated);
                    }
                    statements[i] = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: new_value.clone(),
                        },
                        evidence: evidence.clone(),
                    };
                    created = (*new_value).clone();
                }
                folded += 1;
                changed = true;
            }
            let later = find_later_field_assign(&statements, i, &field_arc);
            let Some(later_index) = later else {
                i += 1;
                continue;
            };
            let Some(later_created) = (match &statements[later_index].kind {
                SemanticStatementKind::Assign { value, .. } => as_new_object(value, &assignments),
                _ => None,
            }) else {
                i += 1;
                continue;
            };
            if !TypeKey::same_definition(&created_object_type(&later_created), &field_type) {
                i += 1;
                continue;
            }
            if !same_closed_type(&created_object_type(&later_created), &field_type) {
                statements.remove(later_index);
                folded += 1;
                changed = true;
                continue;
            }
            if created_arguments(&later_created).len() > created_arguments(&created).len() {
                statements.remove(i);
                folded += 1;
                changed = true;
                continue;
            }
            statements.remove(later_index);
            folded += 1;
            changed = true;
            i += 1;
        }
        if changed {
            rewritten_map.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
    }
    if folded == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten_map),
            folded,
        )
    }
}

fn only_read_here(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    mentions: &IndexMap<i32, i32>,
) -> bool {
    let mut current = value.clone();
    for _depth in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        if mentions.get(id).copied().unwrap_or(0) != 2 {
            return false;
        }
        let Some(next) = assignments.get(id) else {
            return false;
        };
        current = next.clone();
    }
    true
}

fn replace_leftover_object_new_uses(method: SemanticMethod) -> (SemanticMethod, i32) {
    let assignments = AllocationCtorFolding::single_assignments(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        let mut reaching: Vec<(TypeKey, Arc<SemanticExpression>)> = Vec::new();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let (next, added) = rewrite_leftover_object_new(statement, &reaching, &assignments);
            folded += added;
            changed |= next != *statement;
            statements.push(next.clone());
            remember_constructed(&next, &mut reaching);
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
    if folded == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        )
    }
}

fn rewrite_leftover_object_new(
    statement: &SemanticStatement,
    reaching: &[(TypeKey, Arc<SemanticExpression>)],
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> (SemanticStatement, i32) {
    if let SemanticStatementKind::Assign { value, .. } = &statement.kind
        && is_bare_object_new_full(value, assignments).is_some()
    {
        return (statement.clone(), 0);
    }
    let added = std::cell::Cell::new(0i32);
    let next = khymics_core::ir::SemanticExpressionMap::map_statement(statement, &|expr| {
        let replaced = replace_bare_object_new(&expr, reaching, assignments);
        if !Arc::ptr_eq(&replaced, &expr) {
            added.set(added.get() + 1);
        }
        replaced
    });
    (next, added.get())
}

fn replace_bare_object_new(
    expression: &Arc<SemanticExpression>,
    reaching: &[(TypeKey, Arc<SemanticExpression>)],
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let Some(ty) = is_bare_object_new_full(expression, assignments) else {
        return expression.clone();
    };
    if let Some(constructed) = try_reaching_constructed(&ty, reaching) {
        return constructed;
    }
    if AllocationCtorFolding::is_not_constructible(&ty) || DelegateTypes::is_delegate(&ty, None) {
        return expression.clone();
    }
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: ty.clone(),
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
            collection_items: Arc::from(Vec::<khymics_core::ir::CollectionInitializerItem>::new()),
        },
        ty: TypeConstraint::ManagedReference {
            ty: Some(ty),
            evidence: expression.evidence.clone(),
        },
        evidence: expression.evidence.clone(),
    })
}

fn is_bare_object_new_full(
    expression: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<TypeKey> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "call.unknown" | "object_new") {
        return None;
    }
    if AllocationCtorFolding::try_find_method_info(arguments, assignments).is_some() {
        return None;
    }
    AllocationCtorFolding::type_of_unknown_new(expression, assignments, false)
}

fn try_reaching_constructed(
    ty: &TypeKey,
    reaching: &[(TypeKey, Arc<SemanticExpression>)],
) -> Option<Arc<SemanticExpression>> {
    for (candidate_type, candidate_value) in reaching.iter().rev() {
        if TypeKey::same_definition(candidate_type, ty) || candidate_type == ty {
            return Some(candidate_value.clone());
        }
    }
    None
}

fn remember_constructed(
    statement: &SemanticStatement,
    reaching: &mut Vec<(TypeKey, Arc<SemanticExpression>)>,
) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return;
    };
    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
        return;
    }
    match &value.kind {
        SemanticExpressionKind::NewObject { object_type, .. } => {
            reaching.push((object_type.clone(), target.clone()));
        }
        SemanticExpressionKind::Lambda {
            delegate_type,
            graph,
            ..
        } => {
            if let Some(delegate_type) = delegate_type {
                reaching.push((delegate_type.clone(), target.clone()));
            } else if let TypeConstraint::ManagedReference {
                ty: Some(named), ..
            } = &value.ty
            {
                let _ = named;
                let _ = graph;
                reaching.push(((*named).clone(), target.clone()));
            }
        }
        _ => {}
    }
}

fn drop_unread_constructed_allocations(method: SemanticMethod) -> (SemanticMethod, i32) {
    let read = read_locals(&method);
    let mut rewritten_map: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut folded = 0i32;
    for block in method.blocks.clone() {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let drop_it = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. }
                        if !read.contains(id))
                        && is_droppable_constructed_allocation(value));
            if drop_it {
                folded += 1;
                changed = true;
                continue;
            }
            statements.push(statement.clone());
        }
        if changed {
            rewritten_map.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
    }
    if folded == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten_map),
            folded,
        )
    }
}

fn read_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut read: IndexSet<i32> = IndexSet::new();
    for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
        let expressions = match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                SemanticExpressionWalk::all(Some(value))
            }
            _ => SemanticExpressionWalk::all_statement(statement),
        };
        for node in expressions {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                read.insert(*id);
            }
        }
    }
    read
}

fn is_droppable_constructed_allocation(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::NewObject { object_type, arguments, .. }
            if object_type.is_constructed()
                && arguments.iter().all(|arg| matches!(arg.kind, SemanticExpressionKind::Constant { .. })))
}

fn is_object_new_like(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    field_type: Option<&TypeKey>,
) -> Option<TypeKey> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if name.as_ref() != "call.unknown" {
        return None;
    }
    if AllocationCtorFolding::try_find_method_info(arguments, assignments).is_some() {
        return None;
    }
    if arguments.is_empty() {
        let constructed = field_type?;
        if !constructed.is_constructed() {
            return None;
        }
        return Some(constructed.clone());
    }
    let ty = AllocationCtorFolding::type_of_unknown_new(value, assignments, true)?;
    for extra in arguments.iter().skip(1) {
        if AllocationCtorFolding::type_of_unknown_new(&Arc::new(extra.clone()), assignments, true)
            .is_some()
        {
            return None;
        }
    }
    Some(ty)
}

fn declared_type(
    field: &SemanticExpression,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> Option<TypeKey> {
    let SemanticExpressionKind::Field { key, .. } = &field.kind else {
        return None;
    };
    if let Some(looked) =
        fields.and_then(|f| f.find_instance_field_by_name(&key.declaring_type, &key.name, None))
        && let Some(metadata) = type_key_of(&looked.ty)
        && metadata.is_constructed()
    {
        return Some(metadata);
    }
    if let Some(declared) = type_key_of(&field.ty)
        && declared.is_constructed()
    {
        return Some(declared);
    }
    None
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn same_closed_type(left: &TypeKey, right: &TypeKey) -> bool {
    if !TypeKey::same_definition(left, right)
        || left.generic_arguments.len() != right.generic_arguments.len()
    {
        return false;
    }
    left.generic_arguments
        .iter()
        .zip(right.generic_arguments.iter())
        .all(|(a, b)| same_closed_type(a, b))
}

fn find_later_field_assign(
    statements: &[SemanticStatement],
    object_new_index: usize,
    field: &Arc<SemanticExpression>,
) -> Option<usize> {
    for (index, statement) in statements.iter().enumerate().skip(object_new_index + 1) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && same_field_target(field, target)
        {
            return Some(index);
        }
    }
    None
}

fn same_field_target(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
    let (
        SemanticExpressionKind::Field {
            key: lk,
            receiver: lr,
            is_static: ls,
        },
        SemanticExpressionKind::Field {
            key: rk,
            receiver: rr,
            is_static: rs,
        },
    ) = (&left.kind, &right.kind)
    else {
        return false;
    };
    ls == rs
        && lk.name == rk.name
        && TypeKey::same_definition(&lk.declaring_type, &rk.declaring_type)
        && same_receiver_opt(lr, rr)
}

fn same_receiver_opt(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => same_receiver(a, b),
        _ => false,
    }
}

fn same_receiver(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        _ => is_this_like(left) && is_this_like(right),
    }
}

fn is_this_like(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Parameter { name, .. } if name.as_ref() == "this")
        || matches!(&expression.kind, SemanticExpressionKind::Parameter { index, .. } if *index == -1)
        || matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name, .. } if preferred_name.as_deref() == Some("this"))
}

fn as_new_object(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<SemanticExpression> {
    let current = AllocationCtorFolding::unwrap(value, assignments);
    if matches!(current.kind, SemanticExpressionKind::NewObject { .. }) {
        Some(SemanticExpression::clone(&*current))
    } else {
        None
    }
}

fn invented_field_ctor_arguments(
    value: &Arc<SemanticExpression>,
    assignments: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Vec<SemanticExpression> {
    let extras = inline_arguments(value, assignments);
    if extras.len() == 1 {
        extras
    } else {
        Vec::new()
    }
}

fn created_object_type(created: &SemanticExpression) -> TypeKey {
    match &created.kind {
        SemanticExpressionKind::NewObject { object_type, .. } => object_type.clone(),
        _ => TypeKey::new("", "", ""),
    }
}

fn created_arguments(created: &SemanticExpression) -> &[SemanticExpression] {
    match &created.kind {
        SemanticExpressionKind::NewObject { arguments, .. } => arguments,
        _ => &[],
    }
}

/// NOTE(port): `FactDbVirtualDispatchResolver.TryParseTypeUsageName` 本地镜像；
/// usage 名是 `metadata.type:{Assembly}:{FullName}`（程序集空时 `metadata.type::FullName`）。
pub(crate) fn try_parse_type_usage_name(name: &str) -> Option<(String, String)> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_type_usage_name(name)
}

/// NOTE(port): `FactDbVirtualDispatchResolver.TypeKeyFromFullName` 本地镜像。
pub(crate) fn type_key_from_full_name(assembly: &str, full_name: &str) -> Option<TypeKey> {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::type_key_from_full_name(
        assembly, full_name,
    )
}

#[allow(dead_code)]
fn _metadata_method_prefix_marker() -> &'static str {
    METADATA_METHOD_PREFIX
}

fn with_intrinsic_arguments_and_type(
    original: &SemanticExpression,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        access,
        is_slot_address,
        access_width,
        structure_return,
        calls_resolved_method,
        float_registers,
        argument_registers,
        usage_method,
        usage_field,
        ..
    } = &original.kind
    else {
        return Arc::new(original.clone());
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments: Arc::from(arguments),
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
        ty,
        evidence: original.evidence.clone(),
    })
}

/// C# `Allocation` record (649-654)。
#[derive(Clone)]
struct Allocation {
    local_id: i32,
    target: Arc<SemanticExpression>,
    ty: TypeKey,
    arguments: Vec<SemanticExpression>,
    evidence: khymics_core::evidence::EvidenceSet,
}

/// C# `CtorSite` record (656-661)。`evidence` mirrors the C# record; written but not yet read.
#[derive(Clone)]
#[allow(dead_code)]
struct CtorSite {
    block_id: i32,
    statement_index: usize,
    arguments: Vec<SemanticExpression>,
    evidence: khymics_core::evidence::EvidenceSet,
    parameter_types: Arc<[TypeConstraint]>,
}
