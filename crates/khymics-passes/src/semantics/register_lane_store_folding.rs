//! Port of `Khymics.Decompiler/Semantics/RegisterLaneStoreFolding.cs`
//! (both classes: `RegisterLaneArgumentFolding` and `RegisterLaneStoreFolding`).
//!
//! 两寄存器值类型实参：`ldp x0, x1, [elem]` 把 9–16 字节的结构体搬进 x0/x1 再调用，
//! lifting 只把 x0 记成实参，lowering 看到的是 `load.compound_part(v, 0)`——那是整颗 v 的低字，实参就是 v 本身。
//! 一枚寄存器装得下的值类型按值传：掩码盖住整颗值的全部字节时什么也没改，实参就是 v。
//!
//! 两寄存器值类型的两次 lane 存储合成一次整颗写：9–16 字节的值类型经 x0/x1 回来之后，clang 把它写进内存是两条指令；
//! 第一条的值已经是整颗 V，第二条只是同一颗值的高字；两条合起来才是源码里的一次 `arr[i] = v` / `field = v`。
//! 只在同一块内、两个地址相差正好 8 字节、中间没有改写 V 或基址时删掉高字那条。
//!
//! NOTE(port): `RegisterValueConstructionFolding::whole_of_lane_pair` has since
//! landed with a full body, so the `PairOfOneValueStore` branches below are live.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::register_lanes::{
    INSERT as REGISTER_INSERT, LANE_BYTES, LOAD as REGISTER_LOAD, RegisterLanes,
};
use super::register_value_construction_folding::RegisterValueConstructionFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, is_two_register_aggregate,
};
use super::semantic_value_stability::SemanticValueStability;

/// C# `record RegisterLaneStoreFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct RegisterLaneStoreFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// C# `record RegisterLaneArgumentFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct RegisterLaneArgumentFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

type Assigned = HashMap<i32, Vec<Arc<SemanticExpression>>>;

fn collect_assigned(method: &SemanticMethod) -> Assigned {
    let mut assigned: Assigned = HashMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.entry(*id).or_default().push(value.clone());
            }
        }
    }
    assigned
}

/// 两寄存器值类型实参：按被调方形参类型认，`load.compound_part(v, 0)` 就是 v 本身。
pub struct RegisterLaneArgumentFolding;

impl RegisterLaneArgumentFolding {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> RegisterLaneArgumentFoldingResult {
        let Some(abi) = abi else {
            return RegisterLaneArgumentFoldingResult { method, folded: 0 };
        };
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(statement, abi, &definitions, &mut folded);
                if next != *statement {
                    changed = true;
                }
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
            RegisterLaneArgumentFoldingResult { method, folded: 0 }
        } else {
            RegisterLaneArgumentFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        abi: &dyn AbiLayoutClassifier,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let value = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Return { value: Some(value) } => Some(value.clone()),
            _ => None,
        };
        let Some(value) = value else {
            return statement.clone();
        };
        let next = Self::rewrite_expression(&value, abi, definitions, folded);
        if Arc::ptr_eq(&next, &value) || next == value {
            return statement.clone();
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: next,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { .. } => SemanticStatement {
                kind: SemanticStatementKind::Expression { value: next },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { .. } => SemanticStatement {
                kind: SemanticStatementKind::Return { value: Some(next) },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        abi: &dyn AbiLayoutClassifier,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if parameter_types.is_empty() {
            return expression.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for index in 0..arguments.len().min(parameter_types.len()) {
            let declared = &parameter_types[index];

            // 一枚寄存器装得下的值类型（≤8 字节、非 HFA）按值传：掩码盖住整颗值的全部字节时什么也没改，实参就是 v。
            if let Some(single) = Self::value_key(declared)
                && let Some(layout) = abi.try_classify_value_type_return(declared)
                && matches!(
                    layout.kind,
                    Aapcs64TypeKind::Integer | Aapcs64TypeKind::Aggregate
                )
                && layout.size > 0
                && layout.size <= 8
                && !is_two_register_aggregate(Some(&layout))
                && let Some(unmasked) = Self::unmasked_whole_value(
                    &Arc::new(arguments[index].clone()),
                    &single,
                    layout.size,
                    definitions,
                )
            {
                builder.get_or_insert_with(|| arguments.to_vec())[index] = (*unmasked).clone();
                *folded += 1;
                continue;
            }

            let TypeConstraint::ManagedValue { .. } = declared else {
                continue;
            };
            if !is_two_register_aggregate(abi.try_classify_value_type_return(declared).as_ref()) {
                continue;
            }
            let Some(whole) =
                Self::try_whole_value(&Arc::new(arguments[index].clone()), declared, definitions)
            else {
                continue;
            };
            builder.get_or_insert_with(|| arguments.to_vec())[index] = (*whole).clone();
            *folded += 1;
        }

        match builder {
            Some(arguments) => {
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Call {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from(arguments);
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            None => expression.clone(),
        }
    }

    /// `v & M`（任一侧）：v 就是形参类型的值、M 的低 `size` 字节全是 1——零扩展 / 截位没碰到 v 的任何一位，回 v。
    fn unmasked_whole_value(
        argument: &Arc<SemanticExpression>,
        declared: &TypeKey,
        size: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(argument, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let (value, bits) = if matches!(&right.kind, SemanticExpressionKind::Constant { .. }) {
            (left.clone(), right.clone())
        } else {
            (right.clone(), left.clone())
        };
        let covered: u64 = if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (size * 8)) - 1
        };
        SemanticConstants::try_int64(&bits)
            .filter(|raw| (*raw as u64 & covered) == covered)
            .and_then(|_| Self::value_key(&value.ty))
            .filter(|key| TypeKey::same_definition(key, declared))
            .map(|_| value.clone())
    }

    /// 值类型的键：`ManagedValue`，或签名里写成 `Enum` 的同一颗值类型。
    fn value_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    /// lane 0 的来源整颗值就是形参类型时，实参就是它。
    fn try_whole_value(
        argument: &Arc<SemanticExpression>,
        declared: &TypeConstraint,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(argument, definitions);
        let source: Option<Arc<SemanticExpression>> = if let Some((lane, lane_index)) =
            RegisterLanes::try_load_lane(&current)
            && lane_index == 0
        {
            Some(lane)
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
        {
            Some(Arc::new(arguments[0].clone()))
        } else {
            None
        };
        let source = source?;
        let typed = if matches!(&source.ty, TypeConstraint::ManagedValue { .. }) {
            source.clone()
        } else {
            SemanticDefinitions::deref(&source, definitions)
        };
        let TypeConstraint::ManagedValue {
            ty: declared_key, ..
        } = declared
        else {
            return None;
        };
        if let TypeConstraint::ManagedValue { ty: key, .. } = &typed.ty
            && TypeKey::same_definition(key, declared_key)
        {
            Some(source)
        } else {
            None
        }
    }
}

/// 把两寄存器值类型的两次 lane 存储合成一次整颗写。
pub struct RegisterLaneStoreFolding;

impl RegisterLaneStoreFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterLaneStoreFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let context = method.method.declaring_type.clone();
        let assigned = collect_assigned(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        let mut stability: Option<SemanticValueStability> = None;
        let mut predecessors: Option<HashMap<i32, Vec<i32>>> = None;

        let blocks_by_id: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            let mut drop: HashSet<usize> = HashSet::new();
            let mut widened: HashMap<usize, i32> = HashMap::new();
            let mut whole64: HashMap<usize, Arc<SemanticExpression>> = HashMap::new();
            for index in 0..statements.len() {
                let whole_pair = Self::whole_pair_store(&statements[index], &assigned, &method)
                    .or_else(|| {
                        // PairOfOneValueStore 按「_defs at 本句仍成立的定义」看（SemanticValueStability）。
                        stability.get_or_insert_with(|| SemanticValueStability::new(&method));
                        let stability_ref = stability.as_ref().expect("just set");
                        let stable =
                            stability_ref.definitions_at(&definitions, block.id, index as i32);
                        Self::pair_of_one_value_store(&statements[index], &stable, lookup, &context)
                    });
                if let Some(whole_pair) = whole_pair {
                    statements[index] = whole_pair;
                    block_changed = true;
                    folded += 1;
                    continue;
                }

                // 高字局部可能在别的块里另有赋值：按本块里到达这一句的那次赋值认。
                // 先试「唯一前驱里已有整颗字段赋值」这一路。
                let reaching_extra =
                    Self::block_reaching_extension(&definitions, &statements, index);
                let reaching_defs: &IndexMap<i32, Arc<SemanticExpression>> =
                    reaching_extra.as_ref().unwrap_or(&definitions);
                if let Some((aggregate, high_base, high_offset)) =
                    Self::try_high_lane_store(&statements[index], reaching_defs)
                    && Self::find_whole_store(
                        &statements,
                        index,
                        &aggregate,
                        &high_base,
                        high_offset,
                        lookup,
                        &context,
                        reaching_defs,
                        &assigned,
                    )
                    .is_none()
                    && Self::whole_field_assign_before(
                        &method,
                        block,
                        &statements,
                        index,
                        &aggregate,
                        &high_base,
                        high_offset,
                        lookup,
                        &context,
                        &mut predecessors,
                        &blocks_by_id,
                    )
                {
                    drop.insert(index);
                    continue;
                }

                if let Some((aggregate, high_base, high_offset)) =
                    Self::try_high_lane_store(&statements[index], reaching_defs)
                    && let Some(whole) = Self::find_whole_store(
                        &statements,
                        index,
                        &aggregate,
                        &high_base,
                        high_offset,
                        lookup,
                        &context,
                        reaching_defs,
                        &assigned,
                    )
                {
                    drop.insert(index);
                    // 低字那条写的还是 lane 0：写的是整颗 V。
                    if let SemanticStatementKind::StoreIntrinsic { arguments: low, .. } =
                        &statements[whole].kind
                        && (low.len() == 2 || low.len() == 3)
                        && !Self::same_aggregate(&Arc::new(low[0].clone()), &aggregate)
                    {
                        whole64.insert(whole, aggregate.clone());
                    }
                    // 留下的那条写的是整颗值：宽度连高字一起算。
                    if let SemanticStatementKind::StoreIntrinsic {
                        access_width: high, ..
                    } = &statements[index].kind
                        && *high > 0
                    {
                        widened.insert(whole, LANE_BYTES + high);
                    }
                }
            }

            if drop.is_empty() {
                if block_changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(statements),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
                continue;
            }

            folded += drop.len() as i32;
            let final_statements: Vec<SemanticStatement> = statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !drop.contains(index))
                .map(|(index, statement)| {
                    let mut next = statement.clone();
                    if let Some(value) = whole64.get(&index)
                        && let SemanticStatementKind::StoreIntrinsic {
                            name,
                            arguments,
                            access_width,
                            value_count,
                            zero_from,
                        } = &next.kind
                    {
                        let mut new_arguments = arguments.to_vec();
                        new_arguments[0] = (**value).clone();
                        next = SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: next.evidence.clone(),
                        };
                    }
                    if let Some(width) = widened.get(&index)
                        && let SemanticStatementKind::StoreIntrinsic {
                            name,
                            arguments,
                            value_count,
                            zero_from,
                            ..
                        } = &next.kind
                    {
                        next = SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: arguments.clone(),
                                access_width: *width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: next.evidence.clone(),
                        };
                    }
                    next
                })
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(final_statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            RegisterLaneStoreFoldingResult { method, folded: 0 }
        } else {
            RegisterLaneStoreFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// `stp x0, x1, [d]`，x0、x1 是汇合出来的两个局部，每条路上都是同一颗值的低字和高字时，写的就是 x0 定型的那颗值。
    fn whole_pair_store(
        statement: &SemanticStatement,
        assigned: &Assigned,
        method: &SemanticMethod,
    ) -> Option<SemanticStatement> {
        let (store, low, high, place) = Self::pair_store(statement)?;
        let SemanticExpressionKind::Local { id: high_id, .. } = &high.kind else {
            return None;
        };
        if assigned
            .get(&local_id_of(&low)?)
            .is_none_or(|list| list.is_empty())
            || assigned.get(high_id).is_none_or(|list| list.is_empty())
        {
            return None;
        }
        let lows: Vec<Option<i32>> = assigned[&local_id_of(&low)?]
            .iter()
            .map(|value| Self::word_source(value, 0, assigned, 0))
            .collect();
        let highs: Vec<Option<i32>> = assigned[high_id]
            .iter()
            .map(|value| Self::word_source(value, 1, assigned, 0))
            .collect();
        let same_set = lows.iter().all(|source| source.is_some())
            && highs.iter().all(|source| source.is_some())
            && {
                let low_set: HashSet<i32> = lows.iter().filter_map(|s| *s).collect();
                let high_set: HashSet<i32> = highs.iter().filter_map(|s| *s).collect();
                low_set == high_set
            };
        if same_set || Self::paired_in_every_block(method, &low, &high) {
            let mut new_arguments = vec![(*low).clone()];
            new_arguments.extend(place.iter().cloned());
            return Some(SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from("store.unknown"),
                    arguments: Arc::from(new_arguments),
                    access_width: 2 * LANE_BYTES,
                    value_count: store.1,
                    zero_from: store.2,
                },
                evidence: statement.evidence.clone(),
            });
        }
        None
    }

    /// x0（整值局部）、x1 在同样的几块里各赋值一次，每块里 x1 在 x0 之后、是那颗值的第 1 个寄存器字。
    fn paired_in_every_block(
        method: &SemanticMethod,
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
    ) -> bool {
        let low_id = match &low.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return false,
        };
        let high_id = match &high.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return false,
        };
        let mut lows: HashMap<i32, (usize, Arc<SemanticExpression>)> = HashMap::new();
        let mut highs: HashMap<i32, (usize, Arc<SemanticExpression>)> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let sites = if *id == low_id {
                    &mut lows
                } else if *id == high_id {
                    &mut highs
                } else {
                    continue;
                };
                if sites.insert(block.id, (index, value.clone())).is_some() {
                    // TryAdd false：同一块同一局部两次赋值。
                    return false;
                }
            }
        }
        if highs.len() < 2 || lows.len() != highs.len() {
            return false;
        }

        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut predecessor_counts: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            let mut successors = SemanticReachability::successors(block);
            successors.sort();
            successors.dedup();
            for successor in successors {
                *predecessor_counts.entry(successor).or_insert(0) += 1;
            }
        }
        let chain = |start: i32,
                     blocks: &HashMap<i32, &SemanticBlock>,
                     predecessor_counts: &HashMap<i32, i32>|
         -> Vec<i32> {
            let mut chain = vec![start];
            let mut current = start;
            for _hops in 0..4 {
                let Some(block) = blocks.get(&current) else {
                    break;
                };
                let mut successors = SemanticReachability::successors(block);
                successors.sort();
                successors.dedup();
                let [next] = successors.as_slice() else { break };
                if predecessor_counts.get(next).copied().unwrap_or(0) != 1 || chain.contains(next) {
                    break;
                }
                chain.push(*next);
                current = *next;
            }
            chain
        };

        let mut matched: HashSet<i32> = HashSet::new();
        for (low_block, (low_index, low_value)) in &lows {
            let chain_blocks = chain(*low_block, &blocks, &predecessor_counts);
            let pairs: Vec<(&i32, &(usize, Arc<SemanticExpression>))> = highs
                .iter()
                .filter(|(high_block, (high_index, _))| {
                    chain_blocks.contains(high_block)
                        && (**high_block != *low_block || *low_index < *high_index)
                        && !matched.contains(high_block)
                })
                .collect();
            let [(high_block, (_, high_value))] = pairs.as_slice() else {
                return false;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &high_value.kind
            else {
                return false;
            };
            if name.as_ref() != REGISTER_LOAD
                || arguments.len() != 2
                || SemanticConstants::try_int64(&arguments[1]) != Some(1)
            {
                return false;
            }
            let source_ok = matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == low_id)
                || SemanticDefinitions::structurally_equal(
                    &Arc::new(arguments[0].clone()),
                    low_value,
                );
            if !source_ok {
                return false;
            }
            matched.insert(**high_block);
        }
        matched.len() == highs.len()
    }

    /// `stp x0, x1, [d]`，x0 是一颗值类型的值、x1 是同一颗值的第 1 个寄存器字：写的就是那颗值。
    fn pair_of_one_value_store(
        statement: &SemanticStatement,
        definitions: &super::semantic_value_stability::StableDefinitions<'_>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<SemanticStatement> {
        let lookup = lookup?;
        if let Some((store, low, high, place)) = Self::pair_store(statement)
            && let TypeConstraint::ManagedValue { ty: type_key, .. } = &low.ty
        {
            let word = match &high.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    definitions.get(*id).unwrap_or_else(|| high.clone())
                }
                _ => high.clone(),
            };
            if RegisterValueConstructionFolding::whole_of_lane_pair(
                &low, &word, type_key, lookup, context,
            )
            .is_some()
            {
                let mut new_arguments = vec![(*low).clone()];
                new_arguments.extend(place.iter().cloned());
                return Some(SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: Arc::from("store.unknown"),
                        arguments: Arc::from(new_arguments),
                        access_width: 2 * LANE_BYTES,
                        value_count: store.1,
                        zero_from: store.2,
                    },
                    evidence: statement.evidence.clone(),
                });
            }
        }

        let (chosen_store, chosen_low, chosen_high, chosen_place) =
            Self::selected_pair_store(statement)?;
        let snapshot = definitions_snapshot(definitions);
        let chosen_type = Self::selected_type(&chosen_low, &snapshot, 0)?;
        let chosen = RegisterValueConstructionFolding::whole_of_lane_pair_with_definitions(
            &chosen_low,
            &chosen_high,
            &chosen_type,
            lookup,
            context,
            &snapshot,
        )?;
        let mut new_arguments = vec![(*chosen).clone()];
        new_arguments.extend(chosen_place.iter().cloned());
        Some(SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: Arc::from("store.unknown"),
                arguments: Arc::from(new_arguments),
                access_width: 2 * LANE_BYTES,
                value_count: chosen_store.1,
                zero_from: chosen_store.2,
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// 一次两格各 8 字节的成对写 `store.compound(低字, 高字, 地址[, 位移])`，低字是值类型的局部。
    fn pair_store(
        statement: &SemanticStatement,
    ) -> Option<(
        (String, i32, i32),
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound"
            || !matches!(access_width, 0 | 16)
            || arguments.len() < 3
        {
            return None;
        }
        if !matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
            || !matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. })
        {
            return None;
        }
        let rest = &arguments[3..];
        if !(rest.len() == 1
            || (rest.is_empty()
                && !matches!(&arguments[2].kind, SemanticExpressionKind::Constant { .. })))
        {
            return None;
        }
        let mut place: Vec<SemanticExpression> = vec![arguments[2].clone()];
        place.extend(rest.iter().cloned());
        Some((
            (name.to_string(), *value_count, *zero_from),
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            place,
        ))
    }

    /// 一次两格各 8 字节的成对写，低字是一次选择（或装着选择的局部）。
    fn selected_pair_store(
        statement: &SemanticStatement,
    ) -> Option<(
        (String, i32, i32),
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Vec<SemanticExpression>,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound"
            || !matches!(access_width, 0 | 16)
            || arguments.len() < 3
        {
            return None;
        }
        let rest = &arguments[3..];
        if !(rest.len() == 1
            || (rest.is_empty()
                && !matches!(&arguments[2].kind, SemanticExpressionKind::Constant { .. })))
        {
            return None;
        }
        let mut place: Vec<SemanticExpression> = vec![arguments[2].clone()];
        place.extend(rest.iter().cloned());
        Some((
            (name.to_string(), *value_count, *zero_from),
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            place,
        ))
    }

    /// 选择的各臂里说得出的那颗值类型；每一臂都说不出时为 null。
    fn selected_type(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<TypeKey> {
        if depth > 4 {
            return None;
        }
        let defined = match &value.kind {
            SemanticExpressionKind::Local { id, .. } => definitions
                .get(id)
                .cloned()
                .unwrap_or_else(|| value.clone()),
            _ => value.clone(),
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &defined.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let arm_type = |arm: &Arc<SemanticExpression>| -> Option<TypeKey> {
            let arm_defined = match &arm.kind {
                SemanticExpressionKind::Local { id, .. } => definitions
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| value.clone()),
                _ => arm.clone(),
            };
            match &arm_defined.ty {
                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                _ => Self::selected_type(&arm_defined, definitions, depth + 1),
            }
        };
        arm_type(&Arc::new(arguments[1].clone()))
            .or_else(|| arm_type(&Arc::new(arguments[2].clone())))
    }

    /// 值是某颗值（按局部算）的第 `word` 个寄存器字时给出那颗值。
    fn word_source(
        value: &Arc<SemanticExpression>,
        word: i32,
        assigned: &Assigned,
        depth: i32,
    ) -> Option<i32> {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound_part" | REGISTER_LOAD)
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(word as i64)
                && matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::Local { id: _, .. }
                ) =>
            {
                match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => unreachable!(),
                }
            }
            SemanticExpressionKind::Local { id, .. }
                if word == 0 && matches!(&value.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Some(*id)
            }
            SemanticExpressionKind::Local { id, .. } if depth < 4 => {
                let list = assigned.get(id)?;
                match list.as_slice() {
                    [only] => Self::word_source(only, word, assigned, depth + 1),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 高字写之前（本块里它前面的语句、再顺着唯一前驱往上）有一句整颗的字段赋值，f 起于高字位移前 8 字节、与 V 同形。
    #[allow(clippy::too_many_arguments)]
    fn whole_field_assign_before(
        method: &SemanticMethod,
        block: &SemanticBlock,
        statements: &[SemanticStatement],
        high_index: usize,
        aggregate: &Arc<SemanticExpression>,
        high_base: &Arc<SemanticExpression>,
        high_offset: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        predecessors: &mut Option<HashMap<i32, Vec<i32>>>,
        blocks: &HashMap<i32, &SemanticBlock>,
    ) -> bool {
        if lookup.is_none() {
            return false;
        }
        let preds = predecessors.get_or_insert_with(|| Self::build_predecessors(method));
        let mut current_block = block;
        let mut current_statements: &[SemanticStatement] = statements;
        let mut end = high_index;
        for hops in 0..4 {
            for index in (0..end).rev() {
                if Self::is_whole_field_assign(
                    &current_statements[index],
                    aggregate,
                    high_base,
                    high_offset,
                    lookup,
                    context,
                ) {
                    return hops > 0;
                }
                if Self::interferes(&current_statements[index], aggregate, high_base) {
                    return false;
                }
            }
            let Some(pred_slice) = preds.get(&current_block.id).map(|v| v.as_slice()) else {
                return false;
            };
            let [single] = pred_slice else {
                return false;
            };
            let Some(previous) = blocks.get(single) else {
                return false;
            };
            let mut successors = SemanticReachability::successors(*previous);
            successors.sort();
            successors.dedup();
            if successors.len() != 1 {
                return false;
            }
            current_statements = previous.statements.as_ref();
            end = current_statements.len();
            current_block = *previous;
        }
        false
    }

    fn build_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> =
            method.blocks.iter().map(|b| (b.id, Vec::new())).collect();
        for block in &method.blocks {
            let mut successors = SemanticReachability::successors(block);
            successors.sort();
            successors.dedup();
            for successor in successors {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&block.id)
                {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    /// 在 `definitions` 之上补本块里到达 `index` 句的赋值：这一句读的局部若不在表里（多处赋值），取本块里它之前最近的一次赋值。
    /// 不需要扩展时返回 None（调用方直接用全局表），避免每条语句克隆整张定义表。
    fn block_reaching_extension(
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        statements: &[SemanticStatement],
        index: usize,
    ) -> Option<IndexMap<i32, Arc<SemanticExpression>>> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statements[index].kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return None;
        };
        if definitions.contains_key(id) {
            return None;
        }
        for at in (0..index).rev() {
            let SemanticStatementKind::Assign { target, value } = &statements[at].kind else {
                continue;
            };
            let SemanticExpressionKind::Local {
                id: assigned_id, ..
            } = &target.kind
            else {
                continue;
            };
            if *assigned_id != *id {
                continue;
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: value_args,
                ..
            } = &value.kind
            else {
                return None;
            };
            if name.as_ref() != REGISTER_LOAD
                || value_args.len() != 2
                || !matches!(
                    &value_args[0].kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                )
            {
                return None;
            }
            if let SemanticExpressionKind::Local { id: source_id, .. } = &value_args[0].kind
                && statements[(at + 1)..index].iter().any(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id: written, .. } if written == source_id))
                })
            {
                return None;
            }
            let mut extended = definitions.clone();
            extended.insert(*id, value.clone());
            return Some(extended);
        }
        None
    }

    fn try_high_lane_store(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.unknown" || !(arguments.len() == 2 || arguments.len() == 3) {
            return None;
        }
        let source = Self::high_word_source(&SemanticDefinitions::deref(
            &Arc::new(arguments[0].clone()),
            definitions,
        ))?;
        if !matches!(
            &source.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) || !matches!(&source.ty, TypeConstraint::ManagedValue { .. })
        {
            return None;
        }
        let (base, offset) = Self::try_address(arguments)?;
        Some((source, base, offset))
    }

    /// 值是 V 的第 1 个 8 字节寄存器字时给出 V。
    fn high_word_source(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        if let Some((source, lane)) = RegisterLanes::try_load_lane(value) {
            return (lane == 1).then_some(source);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
            && name.as_ref() == "load.compound_part"
            && *access_width == LANE_BYTES
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(1)
        {
            return Some(Arc::new(arguments[0].clone()));
        }
        None
    }

    /// 同一块里往前、往后各找一条 `store.unknown(V, base, off - 8)`，返回它的位置。
    fn find_whole_store(
        statements: &[SemanticStatement],
        high_index: usize,
        aggregate: &Arc<SemanticExpression>,
        high_base: &Arc<SemanticExpression>,
        high_offset: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assigned: &Assigned,
    ) -> Option<usize> {
        for index in (0..high_index).rev() {
            if Self::is_whole_store(
                &statements[index],
                aggregate,
                high_base,
                high_offset,
                definitions,
                assigned,
            ) || Self::is_whole_field_assign(
                &statements[index],
                aggregate,
                high_base,
                high_offset,
                lookup,
                context,
            ) {
                return Some(index);
            }
            if Self::interferes(&statements[index], aggregate, high_base) {
                break;
            }
        }
        for index in (high_index + 1)..statements.len() {
            if Self::is_whole_store(
                &statements[index],
                aggregate,
                high_base,
                high_offset,
                definitions,
                assigned,
            ) || Self::is_whole_field_assign(
                &statements[index],
                aggregate,
                high_base,
                high_offset,
                lookup,
                context,
            ) {
                return Some(index);
            }
            if Self::interferes(&statements[index], aggregate, high_base) {
                break;
            }
        }
        None
    }

    fn is_whole_store(
        statement: &SemanticStatement,
        aggregate: &Arc<SemanticExpression>,
        high_base: &Arc<SemanticExpression>,
        high_offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assigned: &Assigned,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || !(arguments.len() == 2 || arguments.len() == 3) {
            return false;
        }
        if !(Self::same_aggregate(&Arc::new(arguments[0].clone()), aggregate)
            || Self::is_low_word_of(&Arc::new(arguments[0].clone()), aggregate, definitions))
        {
            return false;
        }
        let Some((low_base, low_offset)) = Self::try_address(arguments) else {
            return false;
        };
        (SemanticDefinitions::structurally_equal(&low_base, high_base)
            && low_offset + LANE_BYTES as i64 == high_offset)
            || (low_offset == high_offset && Self::is_one_lane_past(high_base, &low_base, assigned))
    }

    /// 高字的基址局部每一路都是低字基址前移 8。
    fn is_one_lane_past(
        high: &Arc<SemanticExpression>,
        low: &Arc<SemanticExpression>,
        assigned: &Assigned,
    ) -> bool {
        let (
            SemanticExpressionKind::Local { id: high_id, .. },
            SemanticExpressionKind::Local { id: low_id, .. },
        ) = (&high.kind, &low.kind)
        else {
            return false;
        };
        let Some(high_values) = assigned.get(high_id) else {
            return false;
        };
        if high_values.is_empty() {
            return false;
        }
        let steps_from_low = |value: &Arc<SemanticExpression>, assigned: &Assigned| -> bool {
            let Some(from) = Self::step_from(value) else {
                return false;
            };
            from == *low_id
                || assigned.get(low_id).is_some_and(|low_values| {
                    low_values.iter().any(|low_value| {
                        matches!(&low_value.kind, SemanticExpressionKind::Local { id: low_copy, .. } if *low_copy == from)
                    })
                })
                || assigned.get(&from).is_some_and(|from_values| {
                    !from_values.is_empty()
                        && from_values.iter().all(|from_value| {
                            assigned.get(low_id).is_some_and(|low_values| {
                                low_values.iter().any(|low_value| {
                                    SemanticDefinitions::structurally_equal(low_value, from_value)
                                })
                            })
                        })
                })
        };
        high_values.iter().all(|value| match &value.kind {
            SemanticExpressionKind::Local { id: copied_id, .. } => {
                assigned.get(copied_id).is_some_and(|copied_values| {
                    !copied_values.is_empty()
                        && copied_values
                            .iter()
                            .all(|copied| steps_from_low(copied, assigned))
                })
            }
            _ => steps_from_low(value, assigned),
        })
    }

    fn step_from(value: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() == "arm64.address_writeback"
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(LANE_BYTES as i64)
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
        {
            Some(*id)
        } else {
            None
        }
    }

    /// 值是 V 的第 0 个寄存器字。
    fn is_low_word_of(
        value: &Arc<SemanticExpression>,
        aggregate: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let source = SemanticDefinitions::deref(value, definitions);
        if matches!(&value.kind, SemanticExpressionKind::Local { .. })
            && !matches!(&value.ty, TypeConstraint::ManagedValue { .. })
            && Self::same_aggregate(&source, aggregate)
        {
            return true;
        }
        matches!(&source.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, access_width, .. }
            if name.as_ref() == "load.compound_part"
                && *access_width == LANE_BYTES
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(0)
                && Self::same_aggregate(&Arc::new(arguments[0].clone()), aggregate))
    }

    /// 整颗那条在降层时已按地址解成了字段赋值（`this.Min = min`）。
    fn is_whole_field_assign(
        statement: &SemanticStatement,
        aggregate: &Arc<SemanticExpression>,
        high_base: &Arc<SemanticExpression>,
        high_offset: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        let lookup = lookup;
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &target.kind
        else {
            return false;
        };
        let Some(lookup) = lookup else {
            return false;
        };
        Self::same_aggregate(value, aggregate)
            && TypeConstraintShape::same(Some(&target.ty), Some(&aggregate.ty))
            && SemanticDefinitions::structurally_equal(receiver, high_base)
            && Self::field_offset(&receiver.ty, key, lookup, context)
                .is_some_and(|at| at + LANE_BYTES as i64 == high_offset)
    }

    /// 字段在接收者里的位移：值类型按未装箱布局，引用类型按含对象头的位移。
    fn field_offset(
        receiver_ty: &TypeConstraint,
        key: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        match receiver_ty {
            TypeConstraint::ManagedValue { ty, .. } => {
                if lookup.is_value_type(ty, Some(context)) == Some(true) {
                    let fields = lookup.value_type_instance_fields(ty, Some(context))?;
                    let matching: Vec<_> = fields
                        .iter()
                        .filter(|field| field.key.name == key.name)
                        .collect();
                    match matching.as_slice() {
                        [only] => Some(only.offset as i64),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            TypeConstraint::ManagedByRef {
                ty: Some(referenced),
                ..
            } => {
                let _ = referenced;
                None
            }
            TypeConstraint::ManagedReference { .. } => lookup.instance_field_offset(key),
            _ => None,
        }
    }

    fn same_aggregate(
        value: &Arc<SemanticExpression>,
        aggregate: &Arc<SemanticExpression>,
    ) -> bool {
        match (&value.kind, &aggregate.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn interferes(
        statement: &SemanticStatement,
        aggregate: &Arc<SemanticExpression>,
        high_base: &Arc<SemanticExpression>,
    ) -> bool {
        let high_base_id = match &high_base.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && (Self::rewrites(target, aggregate)
                || (high_base_id.is_some()
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if Some(*id) == high_base_id)))
        {
            return true;
        }
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| matches!(&item.kind, SemanticExpressionKind::Call { .. }))
    }

    /// 改写了 V：给它本身赋值，或给它（值类型局部 / 形参）的字段赋值。
    fn rewrites(target: &Arc<SemanticExpression>, aggregate: &Arc<SemanticExpression>) -> bool {
        match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => Self::rewrites(receiver, aggregate),
            _ => Self::same_aggregate(target, aggregate),
        }
    }

    fn try_address(arguments: &[SemanticExpression]) -> Option<(Arc<SemanticExpression>, i64)> {
        let base = Arc::new(arguments[1].clone());
        if arguments.len() == 2 {
            return Some((base, 0));
        }
        SemanticConstants::try_int64(&arguments[2]).map(|offset| (base, offset))
    }
}

fn local_id_of(expression: &Arc<SemanticExpression>) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// StableDefinitions 转成普通快照表（供 WholeOfLanePair 的 definitions 参数）。
fn definitions_snapshot<'a>(
    definitions: &super::semantic_value_stability::StableDefinitions<'a>,
) -> IndexMap<i32, Arc<SemanticExpression>> {
    definitions
        .keys()
        .iter()
        .filter_map(|id| definitions.get(*id).map(|value| (*id, value.clone())))
        .collect()
}

// 保持 REGISTER_INSERT 常量被引用（pair_store 判定用）。
#[allow(dead_code)]
const _INSERT_NAME: &str = REGISTER_INSERT;
