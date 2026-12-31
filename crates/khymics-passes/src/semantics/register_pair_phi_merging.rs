//! Port of `Khymics.Decompiler/Semantics/RegisterPairPhiMerging.cs`.
//!
//! 9–16 字节的值按 AAPCS64 放在 x0:x1 里经过汇合：一条路上是调用返回的整颗值，另一条路上两个都清零，
//! 汇合后再按两寄存器打包。两个 lane 局部在同样的几块里各赋值一次、每块要么是同一颗 T 值的 lane 0 / lane 1、要么都是 0，
//! 且除了这条打包之外不在别处用：在这几块里各补一句整值局部 `w = v` / `w = default(T)`，打包换成 w。
//! 恒等打包（low 的每处赋值都已是完整的 T 值、high 是 low 的第 1 格）时打包恒等于 low 本身。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::dead_local_elimination::DeadLocalElimination;
use super::register_lanes::LOAD as REGISTER_LOAD;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record RegisterPairPhiMergingResult(SemanticMethod Method, int Merged)`.
#[derive(Debug)]
pub struct RegisterPairPhiMergingResult {
    pub method: SemanticMethod,
    pub merged: i32,
}

struct Site {
    block: i32,
    index: usize,
    value: Arc<SemanticExpression>,
}

pub struct RegisterPairPhiMerging;

impl RegisterPairPhiMerging {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterPairPhiMergingResult {
        let context = method.method.declaring_type.clone();
        let mut sites: HashMap<i32, Vec<Site>> = HashMap::new();
        let mut uses: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    sites.entry(*id).or_default().push(Site {
                        block: block.id,
                        index,
                        value: value.clone(),
                    });
                    Self::count_uses(&SemanticExpressionWalk::all(Some(value)), &mut uses);
                    continue;
                }
                for root in SemanticExpressionWalk::roots(statement) {
                    Self::count_uses(&SemanticExpressionWalk::all(Some(&root)), &mut uses);
                }
            }
        }

        let single_definitions: HashMap<i32, Arc<SemanticExpression>> = sites
            .iter()
            .filter(|(_, list)| list.len() == 1)
            .map(|(id, list)| (*id, list[0].value.clone()))
            .collect();
        let mut next = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;

        let mut merged: HashMap<
            (i32, i32),
            (
                Arc<SemanticExpression>,
                HashMap<i32, (usize, Arc<SemanticExpression>)>,
            ),
        > = HashMap::new();
        let mut identity_low: HashMap<(i32, i32), Arc<SemanticExpression>> = HashMap::new();

        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let Some((type_constraint, low, high)) =
                        Self::pack(&expression, lookup, &context)
                    else {
                        continue;
                    };
                    let low_id = match &low.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    let high_id = match &high.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    if merged.contains_key(&(low_id, high_id))
                        || identity_low.contains_key(&(low_id, high_id))
                    {
                        continue;
                    }
                    let (Some(lows), Some(highs)) = (sites.get(&low_id), sites.get(&high_id))
                    else {
                        continue;
                    };
                    if lows.is_empty() || highs.is_empty() {
                        continue;
                    }
                    let type_key = match &type_constraint {
                        TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                        _ => continue,
                    };

                    // 恒等打包：low 局部的每处赋值都已是完整的 T 值，且 high 局部的每处赋值要么直接是 load.register_lane(low, 1)，
                    // 要么与 low 同块配对且是同一颗 T 值的 lane 1。
                    let is_identity = {
                        let low_is_whole = matches!(&low.ty, TypeConstraint::ManagedValue { ty: low_key, .. } if TypeKey::same_definition(low_key, &type_key))
                            && lows.iter().all(|site| {
                                matches!(&site.value.ty, TypeConstraint::ManagedValue { ty: v_key, .. } if TypeKey::same_definition(v_key, &type_key))
                                    && !matches!(&site.value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == REGISTER_LOAD)
                            });
                        low_is_whole
                            && highs.iter().all(|high_site| {
                                let resolved_high =
                                    Self::deref_pure(&high_site.value, &single_definitions);
                                if let SemanticExpressionKind::RuntimeIntrinsic {
                                    name,
                                    arguments,
                                    ..
                                } = &resolved_high.kind
                                    && matches!(name.as_ref(), REGISTER_LOAD | "load.compound_part")
                                    && arguments.len() == 2
                                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == low_id)
                                    && SemanticConstants::try_int64(&arguments[1]) == Some(1)
                                {
                                    return true;
                                }
                                let matching_lows: Vec<&Site> =
                                    lows.iter().filter(|l| l.block == high_site.block).collect();
                                matching_lows.len() == 1
                                    && Self::whole(
                                        &matching_lows[0].value,
                                        &high_site.value,
                                        &type_constraint,
                                        &single_definitions,
                                        0,
                                    )
                                    .is_some()
                            })
                    };
                    if is_identity {
                        identity_low.insert((low_id, high_id), low.clone());
                        continue;
                    }

                    if uses.get(&low_id).copied().unwrap_or(0) != 1
                        || uses.get(&high_id).copied().unwrap_or(0) != 1
                        || lows.len() != highs.len()
                    {
                        continue;
                    }
                    let low_blocks: HashSet<i32> = lows.iter().map(|s| s.block).collect();
                    let high_blocks: HashSet<i32> = highs.iter().map(|s| s.block).collect();
                    if low_blocks.len() != lows.len() || low_blocks != high_blocks {
                        continue;
                    }

                    let mut inserts: HashMap<i32, (usize, Arc<SemanticExpression>)> =
                        HashMap::new();
                    let mut failed = false;
                    for site in lows {
                        let Some(pair) = highs.iter().find(|other| other.block == site.block)
                        else {
                            failed = true;
                            break;
                        };
                        let Some(value) = Self::whole(
                            &site.value,
                            &pair.value,
                            &type_constraint,
                            &single_definitions,
                            0,
                        ) else {
                            failed = true;
                            break;
                        };
                        inserts.insert(site.block, (site.index.max(pair.index), value));
                    }
                    if failed || inserts.len() != lows.len() {
                        continue;
                    }

                    // 打包的类型来自形参（共享泛型里常是 Nullable<object>）：真正装进来的值的类型更准，清零那一路也写成它。
                    let carried = inserts
                        .values()
                        .map(|(_, value)| value.clone())
                        .find(|value| {
                            !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                        })
                        .and_then(|value| match &value.ty {
                            TypeConstraint::ManagedValue { .. } => Some(value.ty.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| type_constraint.clone());
                    let insert_blocks: Vec<i32> = inserts.keys().copied().collect();
                    for block_id in insert_blocks {
                        let (after, value) = inserts[&block_id].clone();
                        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
                        {
                            let mut cleared = (*value).clone();
                            cleared.ty = carried.clone();
                            inserts.insert(block_id, (after, Arc::new(cleared)));
                        }
                    }

                    let whole = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: carried,
                        evidence: expression.evidence.clone(),
                    });
                    next += 1;
                    merged.insert((low_id, high_id), (whole, inserts));
                }
            }
        }

        if merged.is_empty() && identity_low.is_empty() {
            return RegisterPairPhiMergingResult { method, merged: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let next_statement =
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        if let Some((_, low, high)) = Self::pack(&expression, lookup, &context) {
                            let low_id = match &low.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => return expression.clone(),
                            };
                            let high_id = match &high.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => return expression.clone(),
                            };
                            if let Some((whole, _)) = merged.get(&(low_id, high_id)) {
                                return whole.clone();
                            }
                            if let Some(direct) = identity_low.get(&(low_id, high_id)) {
                                return direct.clone();
                            }
                        }
                        expression
                    });
                if next_statement != *statement {
                    changed = true;
                }
                statements.push(next_statement.clone());
                for (whole, inserts) in merged.values() {
                    if let Some((after, value)) = inserts.get(&block.id)
                        && *after == index
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: whole.clone(),
                                value: value.clone(),
                            },
                            evidence: next_statement.evidence.clone(),
                        });
                        changed = true;
                    }
                }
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

        let mut result = SemanticReachability::keep_reachable(&method, &rewritten);
        if !identity_low.is_empty() {
            result = DeadLocalElimination::apply(result);
        }
        RegisterPairPhiMergingResult {
            merged: merged.len() as i32 + identity_low.len() as i32,
            method: result,
        }
    }

    /// `insert.register_lane(insert.register_lane(Default(T), 0, a), 1, b)`（两层次序不限）：T 与两个 lane 局部。
    fn pack(
        expression: &Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<(
        TypeConstraint,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != super::register_lanes::INSERT || arguments.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &arguments[0].kind
        else {
            return None;
        };
        if inner_name.as_ref() != super::register_lanes::INSERT || inner_args.len() != 3 {
            return None;
        }
        match &inner_args[0].kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name: seed_name,
                arguments: seed_args,
                ..
            } if seed_name.as_ref() == "Default" && seed_args.is_empty() => {}
            _ => return None,
        }
        let seed_ty = inner_args[0].ty.clone();
        let TypeConstraint::ManagedValue { .. } = &seed_ty else {
            return None;
        };
        let outer_lane = SemanticConstants::try_int64(&arguments[1])?;
        let inner_lane = SemanticConstants::try_int64(&inner_args[1])?;
        let (low_raw, high_raw) = match (inner_lane, outer_lane) {
            (0, 1) => (inner_args[2].clone(), arguments[2].clone()),
            (1, 0) => (arguments[2].clone(), inner_args[2].clone()),
            _ => return None,
        };
        if !matches!(&low_raw.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let type_key = match &seed_ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => unreachable!(),
        };
        let high = Self::unwrap_lane1_local(Some(&Arc::new(high_raw)), &type_key, lookup, context)?;
        Some((seed_ty, Arc::new(low_raw), high))
    }

    /// 9–15 字节结构体在 AAPCS64 第二寄存器（x1）只使用低 `size - 8` 字节：
    /// 掩码 / 零扩展完整覆盖全部有效位时就是那个高字局部本身。
    fn unwrap_lane1_local(
        expr: Option<&Arc<SemanticExpression>>,
        value_type: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let expr = expr?;
        if matches!(&expr.kind, SemanticExpressionKind::Local { .. }) {
            return Some(expr.clone());
        }
        let size = lookup.and_then(|l| l.unboxed_instance_size(value_type, Some(context)))?;
        if size <= 8 || size >= 16 {
            return None;
        }
        let live_bits = (size - 8) * 8;
        let needed_mask: u64 = if live_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << live_bits) - 1
        };
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "&"
        {
            if let Some(mask_l) = SemanticConstants::try_int64(left)
                && (mask_l as u64 & needed_mask) == needed_mask
                && matches!(&right.kind, SemanticExpressionKind::Local { .. })
            {
                return Some(right.clone());
            }
            if let Some(mask_r) = SemanticConstants::try_int64(right)
                && (mask_r as u64 & needed_mask) == needed_mask
                && matches!(&left.kind, SemanticExpressionKind::Local { .. })
            {
                return Some(left.clone());
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
            && matches!(operator.as_ref(), "zero_extend" | "cast")
            && let SemanticExpressionKind::Unary {
                operator: truncate_op,
                operand: trunc_local,
            } = &operand.kind
            && truncate_op.as_ref() == "truncate"
            && matches!(&trunc_local.kind, SemanticExpressionKind::Local { .. })
            && let TypeConstraint::Integer { width: w, .. } = &operand.ty
            && *w >= live_bits
        {
            return Some(trunc_local.clone());
        }
        None
    }

    /// 一块里的两个 lane：同一颗 T 值的 lane 0 / lane 1 时给出那颗值，两个都是 0 时给出 `Default(T)`；
    /// 两路都是同条件的 `ssa.select` / `cselect` 时逐臂合回整颗值的条件选择。
    fn whole(
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        type_constraint: &TypeConstraint,
        definitions: &HashMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }
        let resolved_low = Self::deref_pure(low, definitions);
        let resolved_high = Self::deref_pure(high, definitions);
        let low_is_default = matches!(&resolved_low.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            || SemanticConstants::try_int64(&resolved_low) == Some(0);
        if low_is_default && SemanticConstants::try_int64(&resolved_high) == Some(0) {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
                ty: type_constraint.clone(),
                evidence: low.evidence.clone(),
            }));
        }

        if let (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: low_name,
                arguments: low_args,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: high_name,
                arguments: high_args,
                ..
            },
        ) = (&resolved_low.kind, &resolved_high.kind)
            && matches!(low_name.as_ref(), "ssa.select" | "cselect")
            && matches!(high_name.as_ref(), "ssa.select" | "cselect")
            && low_args.len() == 3
            && high_args.len() == 3
            && SemanticDefinitions::structurally_equal(
                &Arc::new(low_args[0].clone()),
                &Arc::new(high_args[0].clone()),
            )
            && let Some(whole_true) = Self::whole(
                &Arc::new(low_args[1].clone()),
                &Arc::new(high_args[1].clone()),
                type_constraint,
                definitions,
                depth + 1,
            )
            && let Some(whole_false) = Self::whole(
                &Arc::new(low_args[2].clone()),
                &Arc::new(high_args[2].clone()),
                type_constraint,
                definitions,
                depth + 1,
            )
        {
            let is_default = |expr: &Arc<SemanticExpression>| matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default");
            let merged_type = if !is_default(&whole_true)
                && matches!(&whole_true.ty, TypeConstraint::ManagedValue { .. })
            {
                whole_true.ty.clone()
            } else if matches!(&whole_false.ty, TypeConstraint::ManagedValue { .. }) {
                whole_false.ty.clone()
            } else {
                type_constraint.clone()
            };
            let whole_true = if is_default(&whole_true) {
                Arc::new(SemanticExpression {
                    kind: whole_true.kind.clone(),
                    ty: merged_type.clone(),
                    evidence: whole_true.evidence.clone(),
                })
            } else {
                whole_true
            };
            let whole_false = if is_default(&whole_false) {
                Arc::new(SemanticExpression {
                    kind: whole_false.kind.clone(),
                    ty: merged_type.clone(),
                    evidence: whole_false.evidence.clone(),
                })
            } else {
                whole_false
            };
            let mut kind = resolved_low.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut kind
            {
                *args = Arc::from([
                    low_args[0].clone(),
                    (*whole_true).clone(),
                    (*whole_false).clone(),
                ]);
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: merged_type,
                evidence: resolved_low.evidence.clone(),
            }));
        }

        let value = if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &resolved_low.kind
            && matches!(name.as_ref(), REGISTER_LOAD | "load.compound_part")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            Arc::new(arguments[0].clone())
        } else {
            resolved_low.clone()
        };

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &resolved_high.kind
            && matches!(name.as_ref(), REGISTER_LOAD | "load.compound_part")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(1)
        {
            let source = Arc::new(arguments[0].clone());
            let type_key = match type_constraint {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => return None,
            };
            if matches!(&source.ty, TypeConstraint::ManagedValue { ty: carried, .. } if TypeKey::same_definition(carried, &type_key))
                && (SemanticDefinitions::structurally_equal(&source, &value)
                    || matches!(&value.kind, SemanticExpressionKind::Field { receiver: Some(owner), is_static: false, .. } if SemanticDefinitions::structurally_equal(&source, owner)))
            {
                return Some(source);
            }
        }
        None
    }

    fn deref_pure(
        expression: &Arc<SemanticExpression>,
        definitions: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _step in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return current;
            };
            let Some(next) = definitions.get(id) else {
                return current;
            };
            let allowed = match &next.kind {
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. } => {
                    true
                }
                SemanticExpressionKind::Field {
                    is_static: false, ..
                } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                    name.as_ref(),
                    REGISTER_LOAD | "load.compound_part" | "ssa.select" | "cselect" | "Default"
                ),
                _ => false,
            };
            if !allowed {
                return current;
            }
            current = next.clone();
        }
        current
    }

    fn count_uses(nodes: &[Arc<SemanticExpression>], uses: &mut HashMap<i32, i32>) {
        for node in nodes {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *uses.entry(*id).or_insert(0) += 1;
            }
        }
    }
}
