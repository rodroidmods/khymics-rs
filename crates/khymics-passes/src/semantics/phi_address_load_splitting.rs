//! Port of `Khymics.Decompiler/Semantics/PhiAddressLoadSplitting.cs`.
//! Implemented: `SplitFrameAddressLoads`, `SplitSharedAddressLoads`
//! (shared address read twice), the direct interior-pointer split loop,
//! `DemoteAddressPhiToSelector` (selector demotion, gated by
//! `allow_selector_demotion` exactly as C# `Apply`), and
//! `Sources`/`Movable`/`Inert`/`Pure`.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionRewrite, SemanticExpressionWalk,
    SemanticLocalRenumbering, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::address_form::AddressForm;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;

pub struct PhiAddressLoadSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

/// 撤销 clang 的公共指令下沉：汇合块里只做一次 `ldr x0, [φ]` 搬回每个前驱。
pub struct PhiAddressLoadSplitting;

impl PhiAddressLoadSplitting {
    pub fn apply(
        method: SemanticMethod,
        frame_only: bool,
        allow_selector_demotion: bool,
    ) -> SemanticMethod {
        apply_inner(method, frame_only, allow_selector_demotion).method
    }
}

pub fn apply_result(method: SemanticMethod, frame_only: bool) -> PhiAddressLoadSplittingResult {
    // C# `Apply` 的 `allowSelectorDemotion` 默认值为 true；本签名不带该旗标，按默认走。
    apply_inner(method, frame_only, true)
}

fn apply_inner(
    method: SemanticMethod,
    frame_only: bool,
    allow_selector_demotion: bool,
) -> PhiAddressLoadSplittingResult {
    if method.blocks.iter().any(|b| {
        b.statements
            .iter()
            .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
    }) {
        return PhiAddressLoadSplittingResult { method, split: 0 };
    }
    if frame_only {
        return split_frame_address_loads(method);
    }
    // C# 210：共用地址的读先拆，拆过就对拆完的方法重走一遍 Apply。
    let shared = split_shared_address_loads(method);
    if shared.split > 0 {
        let shared_split = shared.split;
        let rest = apply_inner(shared.method, false, allow_selector_demotion);
        return PhiAddressLoadSplittingResult {
            method: rest.method,
            split: shared_split + rest.split,
        };
    }
    let direct = split_direct(shared.method);
    if direct.split == 0 {
        // C# 344–350：直拆没拆到时才降级，且只在旗标允许时。
        if !allow_selector_demotion {
            return direct;
        }
        let demoted = demote_address_phi_to_selector(direct.method);
        return if demoted.split > 0 {
            demoted
        } else {
            PhiAddressLoadSplittingResult {
                method: demoted.method,
                split: 0,
            }
        };
    }
    if !allow_selector_demotion {
        return direct;
    }
    // C# 369–372：直拆的产物再过一遍选择器降级。
    let direct_split = direct.split;
    let after_direct = demote_address_phi_to_selector(direct.method);
    if after_direct.split > 0 {
        let demoted_split = after_direct.split;
        PhiAddressLoadSplittingResult {
            method: after_direct.method,
            split: direct_split + demoted_split,
        }
    } else {
        PhiAddressLoadSplittingResult {
            method: after_direct.method,
            split: direct_split,
        }
    }
}

fn split_frame_address_loads(method: SemanticMethod) -> PhiAddressLoadSplittingResult {
    let definitions = SemanticDefinitions::collect(&method);
    let mutated_params = mutated_parameters(&method);
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let predecessors = SemanticFlow::predecessors(&method, false, None);
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    let mut defined: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                defined.insert(*id);
                count(value, &mut uses);
            } else {
                for root in SemanticExpressionWalk::roots(statement) {
                    count(&root, &mut uses);
                }
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for join in &method.blocks {
        let Some(first) = join.statements.first() else {
            continue;
        };
        let SemanticStatementKind::Assign { target, value } = &first.kind else {
            continue;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            continue;
        };
        if !name.as_ref().starts_with("load.")
            || arguments.is_empty()
            || !arguments[1..]
                .iter()
                .all(|a| matches!(a.kind, SemanticExpressionKind::Constant { .. }))
        {
            continue;
        }
        let SemanticExpressionKind::Local { id: address_id, .. } = &arguments[0].kind else {
            continue;
        };
        if definitions.contains_key(address_id)
            || !defined.contains(address_id)
            || uses.get(address_id).copied().unwrap_or(0) != 1
        {
            continue;
        }
        let Some(incoming) = predecessors.get(&join.id) else {
            continue;
        };
        if incoming.len() < 2 {
            continue;
        }
        let incoming_ok = incoming.iter().all(|id| {
            blocks.get(id).is_some_and(|block| {
                matches!(block.statements.last().map(|s| &s.kind), Some(SemanticStatementKind::Branch { target_block }) if *target_block == join.id)
                    && !rewritten.contains_key(id)
                    && block.exception_successors == join.exception_successors
            })
        });
        if !incoming_ok {
            continue;
        }
        let values: Vec<Option<Arc<SemanticExpression>>> = incoming
            .iter()
            .map(|id| reaching_address(*id, *address_id, &blocks, &predecessors))
            .collect();
        if values.iter().any(|v| {
            v.as_ref()
                .is_none_or(|value| !rematerializable(value, &definitions, &mutated_params))
        }) {
            continue;
        }
        if !values
            .iter()
            .filter_map(|v| v.as_ref())
            .any(|value| chooses_frame_address(value, &definitions))
        {
            continue;
        }
        for (id, value) in incoming.iter().zip(values.iter()) {
            let block = &blocks[id];
            let load_expr = value_kind_load(first);
            let mut new_args: Vec<SemanticExpression> = Vec::new();
            new_args.push((**value.as_ref().unwrap()).clone());
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: largs, ..
            } = &load_expr.kind
            {
                for a in largs.iter().skip(1) {
                    new_args.push(a.clone());
                }
            }
            let moved_load = with_arguments(&load_expr, new_args);
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let at = statements.len().saturating_sub(1);
            statements.insert(
                at,
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(moved_load),
                    },
                    evidence: first.evidence.clone(),
                },
            );
            rewritten.insert(
                *id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
        rewritten.insert(
            join.id,
            SemanticBlock::with_exception_successors(
                join.id,
                join.statements[1..].to_vec(),
                join.exception_successors.clone(),
            ),
        );
    }
    if rewritten.is_empty() {
        PhiAddressLoadSplittingResult { method, split: 0 }
    } else {
        let count = rewritten.len() as i32;
        let blocks_out: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|b| rewritten.get(&b.id).cloned().unwrap_or_else(|| b.clone()))
            .collect();
        PhiAddressLoadSplittingResult {
            method: AccessPathFolding::with_blocks(&method, blocks_out),
            split: count,
        }
    }
}

fn value_kind_load(statement: &SemanticStatement) -> Arc<SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => value.clone(),
        _ => unreachable!(),
    }
}

fn reaching_address(
    start: i32,
    address: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = start;
    for _steps in 0..16 {
        let block = blocks.get(&current)?;
        for statement in block.statements.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == address)
            {
                return Some(value.clone());
            }
        }
        let incoming = predecessors.get(&current)?;
        if incoming.len() != 1 {
            return None;
        }
        current = incoming[0];
    }
    None
}

fn rematerializable(
    value: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    mutated_params: &IndexSet<i32>,
) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
            SemanticExpressionKind::Parameter { index, .. } => !mutated_params.contains(index),
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(
                    name.as_ref(),
                    "ptr.add" | "ptr.subtract" | "ptr.sub" | "ssa.select" | "cselect"
                ) || name.as_ref().starts_with("arm64.condition.")
            }
            _ => false,
        })
}

fn mutated_parameters(method: &SemanticMethod) -> IndexSet<i32> {
    let mut mutated: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
            {
                mutated.insert(*index);
            }
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(&target.kind, SemanticExpressionKind::Parameter { .. }) =>
                    {
                        if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                            mutated.insert(*index);
                        }
                    }
                    SemanticExpressionKind::Call {
                        parameter_types,
                        arguments,
                        ..
                    } if !parameter_types.is_empty() => {
                        for (i, argument) in arguments.iter().enumerate() {
                            if matches!(
                                parameter_types.get(i),
                                Some(TypeConstraint::ManagedByRef { .. })
                            ) && matches!(
                                &argument.kind,
                                SemanticExpressionKind::Parameter { index: _, .. }
                            ) && let SemanticExpressionKind::Parameter { index, .. } =
                                &argument.kind
                            {
                                mutated.insert(*index);
                            }
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        parameter_types,
                        arguments,
                        ..
                    } if !parameter_types.is_empty() => {
                        for (i, argument) in arguments.iter().enumerate() {
                            if matches!(
                                parameter_types.get(i),
                                Some(TypeConstraint::ManagedByRef { .. })
                            ) && matches!(
                                &argument.kind,
                                SemanticExpressionKind::Parameter { index: _, .. }
                            ) && let SemanticExpressionKind::Parameter { index, .. } =
                                &argument.kind
                            {
                                mutated.insert(*index);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    mutated
}

fn chooses_frame_address(
    value: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    AddressForm::of(value, definitions).is_frame()
        || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3
                && (AddressForm::of(&Arc::new(arguments[1].clone()), definitions).is_frame()
                    || AddressForm::of(&Arc::new(arguments[2].clone()), definitions).is_frame()))
}

fn split_direct(method: SemanticMethod) -> PhiAddressLoadSplittingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut exception_targets: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        let mut succ = SemanticReachability::statement_successors(block);
        succ.sort_unstable();
        succ.dedup();
        for successor in succ {
            predecessors.entry(successor).or_default().push(block.id);
        }
        exception_targets.extend(block.exception_successors.iter().copied());
    }
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    let mut definitions: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push((block.id, index));
                count(value, &mut uses);
            } else {
                for root in SemanticExpressionWalk::roots(statement) {
                    count(&root, &mut uses);
                }
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut split = 0i32;
    for join in &method.blocks {
        if exception_targets.contains(&join.id) {
            continue;
        }
        let Some(incoming) = sources(join.id, &blocks, &predecessors, &exception_targets, false)
        else {
            continue;
        };
        if incoming.len() < 2 {
            continue;
        }
        let mut statements: Vec<SemanticStatement> = rewritten
            .get(&join.id)
            .cloned()
            .unwrap_or_else(|| join.clone())
            .statements
            .to_vec();
        for index in 0..statements.len() {
            let statement = statements[index].clone();
            let load_info = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("load.") && !arguments.is_empty() => {
                            match &arguments[0].kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    Some((*id, target.clone(), value.clone()))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((address_id, load_target, load_expr)) = load_info else {
                if !inert(&statement) {
                    break;
                }
                continue;
            };
            let movable_ok = |rewritten: &IndexMap<i32, SemanticBlock>| -> bool {
                let sites = match definitions.get(&address_id) {
                    Some(s) => s.clone(),
                    None => return false,
                };
                if uses.get(&address_id).copied().unwrap_or(0) != 1 || sites.len() != incoming.len()
                {
                    return false;
                }
                let mut site_blocks: IndexSet<i32> = IndexSet::new();
                for (bid, _) in &sites {
                    if !site_blocks.insert(*bid) {
                        return false;
                    }
                }
                if !incoming.iter().all(|p| sites.iter().any(|(b, _)| b == p)) {
                    return false;
                }
                sites.iter().all(|(bid, idx)| {
                    let block_now = rewritten.get(bid).unwrap_or_else(|| &blocks[bid]);
                    movable(block_now, *idx)
                })
            };
            if !movable_ok(&rewritten) {
                if !inert(&statement) {
                    break;
                }
                continue;
            }
            let sites = definitions.get(&address_id).cloned().unwrap_or_default();
            let any_interior = sites.iter().any(|(bid, idx)| {
                let block_now = rewritten.get(bid).unwrap_or_else(|| &blocks[bid]);
                match &block_now.statements[*idx].kind {
                    SemanticStatementKind::Assign { value, .. } => is_interior_pointer(value),
                    _ => false,
                }
            });
            if !any_interior {
                if !inert(&statement) {
                    break;
                }
                continue;
            }
            for (block_id, site_index) in &sites {
                let block_now = rewritten
                    .get(block_id)
                    .cloned()
                    .unwrap_or_else(|| blocks[block_id].clone());
                let definition_value = match &block_now.statements[*site_index].kind {
                    SemanticStatementKind::Assign { value, .. } => value.clone(),
                    _ => continue,
                };
                let definition_evidence = block_now.statements[*site_index].evidence.clone();
                let mut new_args: Vec<SemanticExpression> = Vec::new();
                new_args.push((*definition_value).clone());
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load_expr.kind
                {
                    for a in arguments.iter().skip(1) {
                        new_args.push(a.clone());
                    }
                }
                let moved_load = with_arguments(&load_expr, new_args);
                let mut new_statements = block_now.statements.to_vec();
                new_statements[*site_index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: load_target.clone(),
                        value: Arc::new(moved_load),
                    },
                    evidence: definition_evidence,
                };
                rewritten.insert(
                    *block_id,
                    SemanticBlock::with_exception_successors(
                        *block_id,
                        new_statements,
                        block_now.exception_successors.clone(),
                    ),
                );
            }
            statements.remove(index);
            rewritten.insert(
                join.id,
                SemanticBlock::with_exception_successors(
                    join.id,
                    statements.clone(),
                    join.exception_successors.clone(),
                ),
            );
            uses.insert(address_id, 0);
            split += 1;
            break;
        }
    }
    if split == 0 {
        PhiAddressLoadSplittingResult { method, split: 0 }
    } else {
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        result.copy_metadata_from(&method, true);
        PhiAddressLoadSplittingResult {
            method: result,
            split,
        }
    }
}

/// IL2CPP_TRACE_PHILOAD=1。
fn phi_load_trace() -> bool {
    crate::cached_env!("IL2CPP_TRACE_PHILOAD") == Some("1")
}

/// 同一个 φ 地址在汇合块开头被读了几次时，把这几次读复制到每条来路末尾（C# `SplitSharedAddressLoads`）。
fn split_shared_address_loads(method: SemanticMethod) -> PhiAddressLoadSplittingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut exception_targets: IndexSet<i32> = IndexSet::new();
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    let mut definitions: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
    for block in &method.blocks {
        let mut succ = SemanticReachability::statement_successors(block);
        succ.sort_unstable();
        succ.dedup();
        for successor in succ {
            predecessors.entry(successor).or_default().push(block.id);
        }
        exception_targets.extend(block.exception_successors.iter().copied());
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.entry(*id).or_default().push((block.id, index));
                count(value, &mut uses);
            } else {
                for root in SemanticExpressionWalk::roots(statement) {
                    count(&root, &mut uses);
                }
            }
        }
    }

    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut split = 0i32;
    for join in &method.blocks {
        if exception_targets.contains(&join.id) {
            continue;
        }
        let Some(incoming) = sources(join.id, &blocks, &predecessors, &exception_targets, false)
        else {
            continue;
        };
        if incoming.len() < 2 {
            continue;
        }
        if incoming.iter().any(|id| rewritten.contains_key(id)) {
            continue;
        }

        // 汇合块开头的一段：经局部地址的读，和夹在中间的纯赋值。
        let mut leading: Vec<(usize, i32)> = Vec::new();
        let mut assigned_before: IndexSet<i32> = IndexSet::new();
        let mut spoiled: IndexSet<i32> = IndexSet::new();
        for (index, statement) in join.statements.iter().enumerate() {
            let load_info = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("load.")
                            && !arguments.is_empty()
                            && matches!(
                                arguments[0].kind,
                                SemanticExpressionKind::Local { .. }
                            ) =>
                        {
                            let loaded = match &target.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            let address = match &arguments[0].kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            Some((loaded, address, value.clone()))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some((loaded, address, load)) = load_info {
                // 读到的局部若在它前面被这一段改写过，挪到来路里就读到了改写前的值。
                if SemanticExpressionWalk::all(Some(&load)).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if assigned_before.contains(id))
                }) {
                    spoiled.insert(address);
                }
                leading.push((index, address));
                assigned_before.insert(loaded);
                continue;
            }
            if !inert(statement) {
                break;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned_before.insert(*id);
            }
        }

        // 按地址分组（组序与键序与 C# GroupBy 一致）。
        let mut groups: IndexMap<i32, Vec<(usize, i32)>> = IndexMap::new();
        for entry in &leading {
            groups.entry(entry.1).or_default().push(*entry);
        }
        let mut moving: IndexSet<usize> = IndexSet::new();
        for (address, group) in &groups {
            if group.len() < 2 || spoiled.contains(address) {
                continue;
            }
            if uses.get(address).copied().unwrap_or(0) != group.len() as i32 {
                continue;
            }
            let Some(sites) = definitions.get(address) else {
                continue;
            };
            if sites.len() != incoming.len() {
                continue;
            }
            // 来路块常是放 φ 拷贝的边块（`x4 = 4; goto 汇合`），地址在它上面那块算：沿直线链往上各找到恰好一处。
            if !incoming.iter().all(|arm| {
                let chain = chain_shared(*arm, &blocks, &predecessors);
                sites.iter().filter(|site| chain.contains(&site.0)).count() == 1
            }) {
                continue;
            }
            let any_matching = sites.iter().any(|(bid, idx)| {
                blocks.get(bid).is_some_and(|b| {
                    matches!(b.statements.get(*idx).map(|s| &s.kind), Some(SemanticStatementKind::Assign { value, .. }) if is_interior_pointer(value) || is_frame_address(value) || is_element_address(value))
                })
            });
            if !any_matching {
                continue;
            }
            for entry in group {
                moving.insert(entry.0);
            }
        }
        // 留在汇合块、排在某次挪走的读前面的语句不能读那次读的结果（挪走之后它在来路里就先赋上了）。
        if moving.is_empty()
            || leading.iter().any(|entry| {
                !moving.contains(&entry.0) && reads_moved_target(join, &moving, entry.0)
            })
        {
            continue;
        }
        let leading_max = leading.iter().map(|entry| entry.0).max();
        let blocked = match leading_max {
            None => false,
            Some(max_index) => (0..=max_index).any(|index| {
                !moving.contains(&index)
                    && leading.iter().all(|entry| entry.0 != index)
                    && reads_moved_target(join, &moving, index)
            }),
        };
        if blocked {
            continue;
        }

        let mut copied_indices: Vec<usize> = moving.iter().copied().collect();
        copied_indices.sort_unstable();
        let copied: Vec<SemanticStatement> = copied_indices
            .iter()
            .map(|index| join.statements[*index].clone())
            .collect();
        let addresses: IndexSet<i32> = leading
            .iter()
            .filter(|entry| moving.contains(&entry.0))
            .map(|entry| entry.1)
            .collect();
        for arm_id in &incoming {
            // 这条路上地址算成了什么：之后到路末没改写它读到的局部、算式是纯的，就把读里的地址局部换成它
            // （地址局部在各路各赋一次，单赋值定义看不见它，帧恢复 / 字段折叠要直接看到 `sp + c`）。
            let chain = chain_shared(*arm_id, &blocks, &predecessors);
            let mut values: IndexMap<i32, SemanticExpression> = IndexMap::new();
            for address in &addresses {
                let Some(site) = definitions
                    .get(address)
                    .and_then(|sites| sites.iter().find(|site| chain.contains(&site.0)).copied())
                else {
                    continue;
                };
                let Some(value) = blocks.get(&site.0).and_then(|b| {
                    match b.statements.get(site.1).map(|s| &s.kind) {
                        Some(SemanticStatementKind::Assign { value, .. }) => Some(value.clone()),
                        _ => None,
                    }
                }) else {
                    continue;
                };
                if pure(&value)
                    && !rewritten_after_shared(
                        &value,
                        site,
                        &chain,
                        *arm_id,
                        &blocks,
                        &predecessors,
                    )
                {
                    values.insert(*address, (*value).clone());
                }
            }
            let arm = &blocks[arm_id];
            let placed: Vec<SemanticStatement> = copied
                .iter()
                .map(|statement| {
                    if values.is_empty() {
                        statement.clone()
                    } else {
                        SemanticExpressionMap::map_statement(
                            statement,
                            &|node: Arc<SemanticExpression>| {
                                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                                    && let Some(computed) = values.get(id)
                                {
                                    Arc::new(computed.clone())
                                } else {
                                    node
                                }
                            },
                        )
                    }
                })
                .collect();
            let at = arm.statements.len().saturating_sub(1);
            let mut new_statements: Vec<SemanticStatement> = arm.statements[..at].to_vec();
            new_statements.extend(placed);
            new_statements.extend(arm.statements[at..].iter().cloned());
            rewritten.insert(
                *arm_id,
                SemanticBlock::with_exception_successors(
                    arm.id,
                    new_statements,
                    arm.exception_successors.clone(),
                ),
            );
        }

        let kept: Vec<SemanticStatement> = join
            .statements
            .iter()
            .enumerate()
            .filter(|(index, _)| !moving.contains(index))
            .map(|(_, statement)| statement.clone())
            .collect();
        rewritten.insert(
            join.id,
            SemanticBlock::with_exception_successors(
                join.id,
                kept,
                join.exception_successors.clone(),
            ),
        );
        if phi_load_trace() {
            let arms = incoming
                .iter()
                .map(|arm| format!("B{arm}"))
                .collect::<Vec<_>>()
                .join(",");
            eprintln!(
                "[phiload] {} B{}: 共用地址的 {} 次读挪进 {}",
                method.method,
                join.id,
                copied.len(),
                arms
            );
        }
        split += 1;
    }

    if split == 0 {
        PhiAddressLoadSplittingResult { method, split: 0 }
    } else {
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        result.copy_metadata_from(&method, true);
        PhiAddressLoadSplittingResult {
            method: result,
            split,
        }
    }
}

/// 到来路块为止的直线链：来路块本身，往上只要唯一前驱只通向它就接上（至多 6 块）。
fn chain_shared(
    arm: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
) -> IndexSet<i32> {
    let mut chain: IndexSet<i32> = IndexSet::from([arm]);
    let mut current = arm;
    while chain.len() < 6 {
        let Some(above) = predecessors.get(&current) else {
            break;
        };
        if above.len() != 1 {
            break;
        }
        let upper = above[0];
        if chain.contains(&upper) {
            break;
        }
        let Some(upper_block) = blocks.get(&upper) else {
            break;
        };
        let mut succ = SemanticReachability::statement_successors(upper_block);
        succ.sort_unstable();
        succ.dedup();
        if succ.len() != 1 {
            break;
        }
        chain.insert(upper);
        current = upper;
    }
    chain
}

/// 地址算式读到的局部在它之后、到来路块末尾之间被改写过（直线链按块序从定义块走到来路块）。
fn rewritten_after_shared(
    value: &SemanticExpression,
    site: (i32, usize),
    chain: &IndexSet<i32>,
    arm: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
) -> bool {
    let read: IndexSet<i32> = SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    let mut order: Vec<i32> = Vec::new();
    let mut current = arm;
    loop {
        order.insert(0, current);
        if current == site.0 || !chain.contains(&current) || order.len() > chain.len() {
            break;
        }
        let Some(above) = predecessors.get(&current) else {
            break;
        };
        if above.len() != 1 {
            break;
        }
        current = above[0];
    }
    for block_id in &order {
        let Some(block) = blocks.get(block_id) else {
            continue;
        };
        let start = if *block_id == site.0 { site.1 + 1 } else { 0 };
        for statement in block.statements.iter().skip(start) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && read.contains(id)
            {
                return true;
            }
        }
    }
    false
}

fn reads_moved_target(join: &SemanticBlock, moving: &IndexSet<usize>, index: usize) -> bool {
    let targets: IndexSet<i32> = moving
        .iter()
        .copied()
        .filter(|moved| *moved > index)
        .filter_map(|moved| match join.statements.get(moved).map(|s| &s.kind) {
            Some(SemanticStatementKind::Assign { target, .. }) => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        })
        .collect();
    SemanticExpressionWalk::roots(&join.statements[index])
        .iter()
        .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
        .any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if targets.contains(id))
        })
}

fn with_arguments(
    expression: &Arc<SemanticExpression>,
    arguments: Vec<SemanticExpression>,
) -> SemanticExpression {
    let mut e = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        arguments: args, ..
    } = &mut e.kind
    {
        *args = Arc::from(arguments);
    }
    e
}

fn count(expression: &SemanticExpression, uses: &mut IndexMap<i32, i32>) {
    for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            *uses.entry(*id).or_insert(0) += 1;
        }
    }
}

pub fn sources(
    join: i32,
    blocks: &IndexMap<i32, SemanticBlock>,
    predecessors: &IndexMap<i32, Vec<i32>>,
    exception_targets: &IndexSet<i32>,
    through_joins: bool,
) -> Option<Vec<i32>> {
    let direct = predecessors.get(&join)?;
    let mut result: Vec<i32> = Vec::new();
    let mut pending: Vec<(i32, usize)> = direct.iter().rev().map(|p| (*p, 0)).collect();
    while let Some((current, hops)) = pending.pop() {
        let block = blocks.get(&current)?;
        let mut succ = SemanticReachability::statement_successors(block);
        succ.sort_unstable();
        succ.dedup();
        if succ.len() != 1 || hops > 8 {
            return None;
        }
        let is_bare_branch = block.statements.len() == 1
            && matches!(
                block.statements[0].kind,
                SemanticStatementKind::Branch { .. }
            );
        if is_bare_branch
            && !exception_targets.contains(&current)
            && let Some(above) = predecessors.get(&current)
            && (above.len() == 1 || (through_joins && above.len() > 1))
            && above.iter().all(|item| {
                blocks.get(item).is_some_and(|b| {
                    let mut s = SemanticReachability::statement_successors(b);
                    s.sort_unstable();
                    s.dedup();
                    s.len() == 1
                })
            })
        {
            for item in above.iter().rev() {
                pending.push((*item, hops + 1));
            }
            continue;
        }
        result.push(current);
    }
    let mut seen: IndexSet<i32> = IndexSet::new();
    if result.iter().all(|id| seen.insert(*id)) {
        Some(result)
    } else {
        None
    }
}

fn movable(block: &SemanticBlock, index: usize) -> bool {
    for next in index + 1..block.statements.len() {
        let statement = &block.statements[next];
        if matches!(statement.kind, SemanticStatementKind::Branch { .. }) {
            continue;
        }
        if !inert(statement) {
            return false;
        }
    }
    true
}

fn inert(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
        if matches!(target.kind, SemanticExpressionKind::Local { .. }) && pure(value))
}

pub fn pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Unary { operand, .. } => pure(operand),
        SemanticExpressionKind::Binary { left, right, .. } => pure(left) && pure(right),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add" | "ptr.sub" | "ssa.select" | "cselect"
        ) || name.as_ref().starts_with("arm64.condition.") =>
        {
            arguments.iter().all(pure)
        }
        _ => false,
    }
}

/// 将「仅在各分支被赋为字段地址（或含字段地址的 ssa.select/字串槽）、且在汇合后仅作为 `load.unknown(p)` 基址读取」的
/// 地址 φ 降级为布尔选择器 `sel` 并在原读取点改写为 `ssa.select(sel, load.unknown(addrA), load.unknown(addrB))`
/// （C# `DemoteAddressPhiToSelector`）。
fn demote_address_phi_to_selector(method: SemanticMethod) -> PhiAddressLoadSplittingResult {
    let single_defs = SemanticDefinitions::collect(&method);
    let blocks_by_id: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let preds = SemanticFlow::predecessors(&method, false, None);
    let mut def_sites: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
    let mut use_sites: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
    let mut local_write_sites: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
    let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
    let mut assign_values: IndexMap<i32, Vec<SemanticExpression>> = IndexMap::new();
    let mut expanded_by_site: IndexMap<(i32, usize), SemanticExpression> = IndexMap::new();
    let mut non_bare_load_uses: IndexSet<i32> = IndexSet::new();
    // 同块内「派生地址赋值 target = ptr.sub(prev, c)」对 prev 的读取：若 target 自身也被降级，则该读取随之消失。
    let mut derived_address_uses: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
    let mut bare_load_uses: IndexSet<i32> = IndexSet::new();
    let mut max_local = 0i32;

    for block in &method.blocks {
        let mut same_block_addrs: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for (stmt_idx, statement) in block.statements.iter().enumerate() {
            let mut effective_local: Option<SemanticExpression> = None;
            let mut is_assign_local = false;
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            {
                is_assign_local = true;
                let target_id = *target_id;
                let mut expanded_refs: Vec<i32> = Vec::new();
                let effective = expand_same_block_address(
                    value,
                    &same_block_addrs,
                    target_id,
                    &mut expanded_refs,
                );
                if !expanded_refs.is_empty() {
                    expanded_by_site.insert((block.id, stmt_idx), effective.clone());
                    for ref_id in &expanded_refs {
                        derived_address_uses
                            .entry(*ref_id)
                            .or_default()
                            .insert(target_id);
                    }
                }
                *assign_counts.entry(target_id).or_insert(0) += 1;
                assign_values
                    .entry(target_id)
                    .or_default()
                    .push(effective.clone());
                def_sites
                    .entry(target_id)
                    .or_default()
                    .push((block.id, stmt_idx));
                local_write_sites
                    .entry(target_id)
                    .or_default()
                    .push((block.id, stmt_idx));
                // 若目标被重新赋值，先清掉块内旧地址映射，再按展开后的地址登记。
                same_block_addrs.shift_remove(&target_id);
                let stale: Vec<i32> = same_block_addrs
                    .iter()
                    .filter(|(_, addr)| {
                        SemanticExpressionWalk::all(Some(&Arc::new((*addr).clone()))).iter().any(
                            |node| {
                                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id)
                            },
                        )
                    })
                    .map(|(key, _)| *key)
                    .collect();
                for key in stale {
                    same_block_addrs.shift_remove(&key);
                }
                if is_address_or_string_slot(&effective) {
                    same_block_addrs.insert(target_id, effective.clone());
                }
                effective_local = Some(effective);
            }

            for root in SemanticExpressionWalk::roots(statement) {
                for by_ref_id in SemanticFlow::by_ref_locals(&root) {
                    local_write_sites
                        .entry(by_ref_id)
                        .or_default()
                        .push((block.id, stmt_idx));
                }
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && *id < SemanticLocalRenumbering::NESTED_BASE
                {
                    max_local = max_local.max(*id);
                }
            }

            let roots: Vec<Arc<SemanticExpression>> = if is_assign_local {
                let body = expanded_by_site
                    .get(&(block.id, stmt_idx))
                    .cloned()
                    .unwrap_or_else(|| effective_local.clone().unwrap());
                vec![Arc::new(body)]
            } else {
                SemanticExpressionWalk::roots(statement)
            };
            for root in &roots {
                walk_uses_demote(
                    root,
                    false,
                    block.id,
                    stmt_idx,
                    &mut bare_load_uses,
                    &mut non_bare_load_uses,
                    &mut use_sites,
                );
            }
        }
    }

    // (selector, arms)
    let mut candidates: IndexMap<i32, (SemanticExpression, Vec<SemanticExpression>)> =
        IndexMap::new();
    for (id, values) in &assign_values {
        if values.len() < 2
            || !bare_load_uses.contains(id)
            || non_bare_load_uses.contains(id)
            || !values.iter().all(|v| {
                is_address_or_string_slot(v)
                    && stable_and_pure_address(
                        *id,
                        v,
                        &single_defs,
                        &assign_counts,
                        &local_write_sites,
                        &def_sites,
                        &use_sites,
                        &blocks_by_id,
                        &preds,
                    )
            })
            || !values.iter().any(contains_interior_pointer)
        {
            continue;
        }
        let mut distinct: Vec<SemanticExpression> = Vec::new();
        for v in values {
            if !distinct.iter().any(|d| {
                SemanticDefinitions::structurally_equal(&Arc::new(d.clone()), &Arc::new(v.clone()))
            }) {
                distinct.push(v.clone());
            }
        }
        if !(2..=8).contains(&distinct.len()) {
            continue;
        }
        // 所有臂都是同常量位移的托管对象内址（如循环里的 `ptr.add(24, arr)` 读长度）属于共同位移提公因式范畴，
        // 由 AddressPhiLoadFolding / LockstepAddressRebasing 处理，不能降级成布尔选择器。
        if has_common_reference_displacement(&distinct) {
            continue;
        }
        let ev = values[0].evidence.clone();
        let sel_type = if distinct.len() == 2 {
            TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: ev.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        } else {
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: ev.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        max_local += 1;
        let sel = SemanticExpression::local(max_local, None, sel_type, ev);
        candidates.insert(*id, (sel, distinct));
    }

    // 不动点剪枝：若某候选的同块派生地址目标未能成为候选，则该候选仍被原地址语句使用，不能降级。
    let mut pruned = true;
    while pruned {
        pruned = false;
        let ids: Vec<i32> = candidates.keys().copied().collect();
        for id in ids {
            if derived_address_uses
                .get(&id)
                .is_some_and(|users| users.iter().any(|u| !candidates.contains_key(u)))
            {
                candidates.shift_remove(&id);
                pruned = true;
            }
        }
    }

    if candidates.is_empty() {
        return PhiAddressLoadSplittingResult { method, split: 0 };
    }

    // 若某臂地址含实例字段读（如 this.tierColors），在该定义块捕获进单赋值局部，保证跨调用求值顺序与别名安全。
    let max_local_cell = Cell::new(max_local);
    let captured_fields: RefCell<IndexMap<String, (SemanticExpression, SemanticExpression)>> =
        RefCell::new(IndexMap::new());
    let mut block_field_captures: IndexMap<i32, Vec<(SemanticExpression, SemanticExpression)>> =
        IndexMap::new();
    {
        let candidate_ids: Vec<i32> = candidates.keys().copied().collect();
        for id in candidate_ids {
            let (selector, arms) = candidates.get(&id).cloned().unwrap();
            let rewritten_arms: Vec<SemanticExpression> = arms
                .iter()
                .map(|arm| {
                    let mapped = SemanticExpressionMap::map(
                        Arc::new(arm.clone()),
                        &|node: Arc<SemanticExpression>| {
                            if matches!(
                                &node.kind,
                                SemanticExpressionKind::Field {
                                    is_static: false,
                                    ..
                                }
                            ) {
                                let key = SemanticDump::expression(&node);
                                let existing = {
                                    let fields = captured_fields.borrow();
                                    fields.get(&key).map(|cap| cap.1.clone())
                                };
                                if let Some(local) = existing {
                                    return Arc::new(local);
                                }
                                let next_id = max_local_cell.get() + 1;
                                max_local_cell.set(next_id);
                                let local = SemanticExpression::local(
                                    next_id,
                                    None,
                                    node.ty.clone(),
                                    node.evidence.clone(),
                                );
                                captured_fields
                                    .borrow_mut()
                                    .insert(key, ((*node).clone(), local.clone()));
                                Arc::new(local)
                            } else {
                                node
                            }
                        },
                    );
                    (*mapped).clone()
                })
                .collect();
            candidates.insert(id, (selector, rewritten_arms));
        }
    }
    if !captured_fields.borrow().is_empty() {
        for block in &method.blocks {
            let mut seen_keys: IndexSet<String> = IndexSet::new();
            for (stmt_idx, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign {
                    target,
                    value: raw_v,
                } = &statement.kind
                    && let SemanticExpressionKind::Local { id: tid, .. } = &target.kind
                    && candidates.contains_key(tid)
                {
                    let eff_v = expanded_by_site
                        .get(&(block.id, stmt_idx))
                        .cloned()
                        .unwrap_or_else(|| (**raw_v).clone());
                    for field_arc in SemanticExpressionWalk::all(Some(&Arc::new(eff_v))) {
                        if !matches!(
                            &field_arc.kind,
                            SemanticExpressionKind::Field {
                                is_static: false,
                                ..
                            }
                        ) {
                            continue;
                        }
                        let key = SemanticDump::expression(&field_arc);
                        let cap = {
                            let fields = captured_fields.borrow();
                            fields.get(&key).cloned()
                        };
                        if let Some(cap) = cap
                            && seen_keys.insert(key)
                        {
                            block_field_captures.entry(block.id).or_default().push(cap);
                        }
                    }
                }
            }
        }
    }

    let split_cell = Cell::new(0i32);
    let mut new_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
    for block in &method.blocks {
        let mut out_stmts: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        let mut emitted_captures = false;
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            let cand_local = match &stmt.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => candidates.get(id).cloned(),
                    _ => None,
                },
                _ => None,
            };
            if let Some(cand) = cand_local {
                if !emitted_captures && let Some(cap_list) = block_field_captures.get(&block.id) {
                    emitted_captures = true;
                    for (cap_field, cap_local) in cap_list {
                        out_stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(cap_local.clone()),
                                value: Arc::new(cap_field.clone()),
                            },
                            evidence: cap_field.evidence.clone(),
                        });
                    }
                }
                let mut eff_v = match &stmt.kind {
                    SemanticStatementKind::Assign { value: raw_v, .. } => expanded_by_site
                        .get(&(block.id, stmt_idx))
                        .cloned()
                        .unwrap_or_else(|| (**raw_v).clone()),
                    _ => unreachable!(),
                };
                if !captured_fields.borrow().is_empty() {
                    let mapped =
                        SemanticExpressionMap::map(Arc::new(eff_v), &|node: Arc<
                            SemanticExpression,
                        >| {
                            if matches!(
                                &node.kind,
                                SemanticExpressionKind::Field {
                                    is_static: false,
                                    ..
                                }
                            ) {
                                let key = SemanticDump::expression(&node);
                                let local = {
                                    let fields = captured_fields.borrow();
                                    fields.get(&key).map(|cap| cap.1.clone())
                                };
                                if let Some(local) = local {
                                    return Arc::new(local);
                                }
                            }
                            node
                        });
                    eff_v = (*mapped).clone();
                }
                let arm_index = cand
                    .1
                    .iter()
                    .position(|d| {
                        SemanticDefinitions::structurally_equal(
                            &Arc::new(d.clone()),
                            &Arc::new(eff_v.clone()),
                        )
                    })
                    .map(|i| i as i32)
                    .unwrap_or(-1);
                let sel_value = if cand.1.len() == 2 {
                    ConstValue::Bool(arm_index == 0)
                } else {
                    ConstValue::I32(arm_index)
                };
                out_stmts.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(cand.0.clone()),
                        value: Arc::new(SemanticExpression::constant(
                            sel_value,
                            cand.0.ty.clone(),
                            stmt.evidence.clone(),
                        )),
                    },
                    evidence: stmt.evidence.clone(),
                });
                continue;
            }

            let updated = SemanticExpressionRewrite::statement(
                stmt,
                &|expr: Arc<SemanticExpression>| {
                    let load_arm = match &expr.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                            match &arguments[0].kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    let rest_ok = arguments.len() == 1
                                        || (arguments.len() == 2
                                            && SemanticConstants::try_int64(&arguments[1])
                                                == Some(0));
                                    if rest_ok {
                                        candidates.get(id).cloned()
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let Some(cand) = load_arm else {
                        return expr;
                    };
                    split_cell.set(split_cell.get() + 1);
                    if cand.1.len() == 2 {
                        let load0 = with_arguments(&expr, vec![cand.1[0].clone()]);
                        let load1 = with_arguments(&expr, vec![cand.1[1].clone()]);
                        Arc::new(with_name_and_arguments(
                            &expr,
                            "ssa.select",
                            vec![cand.0.clone(), load0, load1],
                        ))
                    } else {
                        let bool_type = TypeConstraint::Integer {
                            width: 1,
                            signedness: Signedness::Unsigned,
                            evidence: expr.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        };
                        let mut chain =
                            with_arguments(&expr, vec![cand.1[cand.1.len() - 1].clone()]);
                        for arm_idx in (0..cand.1.len() - 1).rev() {
                            let cond = SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from("=="),
                                    left: Arc::new(cand.0.clone()),
                                    right: Arc::new(SemanticExpression::constant(
                                        ConstValue::I32(arm_idx as i32),
                                        cand.0.ty.clone(),
                                        expr.evidence.clone(),
                                    )),
                                },
                                ty: bool_type.clone(),
                                evidence: expr.evidence.clone(),
                            };
                            let inner = with_arguments(&expr, vec![cand.1[arm_idx].clone()]);
                            chain = with_name_and_arguments(
                                &expr,
                                "ssa.select",
                                vec![cond, inner, chain],
                            );
                        }
                        Arc::new(chain)
                    }
                },
                false,
            );
            out_stmts.push(updated);
        }
        new_blocks.push(SemanticBlock::with_exception_successors(
            block.id,
            out_stmts,
            block.exception_successors.clone(),
        ));
    }

    let split = split_cell.get();
    if split == 0 {
        PhiAddressLoadSplittingResult { method, split: 0 }
    } else {
        PhiAddressLoadSplittingResult {
            method: AccessPathFolding::with_blocks(&method, new_blocks),
            split,
        }
    }
}

fn with_name_and_arguments(
    expression: &Arc<SemanticExpression>,
    name: &str,
    arguments: Vec<SemanticExpression>,
) -> SemanticExpression {
    let mut e = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name: n,
        arguments: args,
        ..
    } = &mut e.kind
    {
        *n = Arc::from(name);
        *args = Arc::from(arguments);
    }
    e
}

fn expand_same_block_address(
    expr: &SemanticExpression,
    same_block_addrs: &IndexMap<i32, SemanticExpression>,
    target_id: i32,
    expanded_refs: &mut Vec<i32>,
) -> SemanticExpression {
    fn record(
        id: i32,
        replacement: &SemanticExpression,
        list: &mut Vec<i32>,
    ) -> SemanticExpression {
        list.push(id);
        replacement.clone()
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expr.kind
        && matches!(name.as_ref(), "ptr.add" | "ptr.subtract" | "ptr.sub")
        && arguments.len() == 2
    {
        let lhs = &arguments[0];
        let rhs = &arguments[1];
        let mut changed = false;
        let new_lhs = match &lhs.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id != target_id && same_block_addrs.contains_key(id) =>
            {
                changed = true;
                record(*id, &same_block_addrs[id], expanded_refs)
            }
            _ => lhs.clone(),
        };
        let new_rhs = match &rhs.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id != target_id && same_block_addrs.contains_key(id) =>
            {
                changed = true;
                record(*id, &same_block_addrs[id], expanded_refs)
            }
            _ => rhs.clone(),
        };
        if !changed {
            return expr.clone();
        }
        return with_arguments(&Arc::new(expr.clone()), vec![new_lhs, new_rhs]);
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expr.kind
        && matches!(operator.as_ref(), "+" | "-")
    {
        let mut changed = false;
        let new_l = match &left.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id != target_id && same_block_addrs.contains_key(id) =>
            {
                changed = true;
                record(*id, &same_block_addrs[id], expanded_refs)
            }
            _ => (**left).clone(),
        };
        let new_r = match &right.kind {
            SemanticExpressionKind::Local { id, .. }
                if *id != target_id && same_block_addrs.contains_key(id) =>
            {
                changed = true;
                record(*id, &same_block_addrs[id], expanded_refs)
            }
            _ => (**right).clone(),
        };
        if !changed {
            return expr.clone();
        }
        return SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(new_l),
                right: Arc::new(new_r),
            },
            ty: expr.ty.clone(),
            evidence: expr.evidence.clone(),
        };
    }
    expr.clone()
}

fn walk_uses_demote(
    expr: &Arc<SemanticExpression>,
    bare_base: bool,
    block_id: i32,
    stmt_idx: usize,
    bare_load_uses: &mut IndexSet<i32>,
    non_bare_load_uses: &mut IndexSet<i32>,
    use_sites: &mut IndexMap<i32, Vec<(i32, usize)>>,
) {
    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
        if bare_base {
            bare_load_uses.insert(*id);
            use_sites.entry(*id).or_default().push((block_id, stmt_idx));
        } else {
            non_bare_load_uses.insert(*id);
        }
        return;
    }
    // Children 的第 0 个即 intrinsic 的 arguments[0]（见 SemanticExpressionWalk.children 顺序）。
    let parent_bare = match &expr.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" => {
            arguments.len() == 1
                || (arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]) == Some(0))
        }
        _ => false,
    };
    for (child_idx, child) in SemanticExpressionWalk::children(expr)
        .into_iter()
        .enumerate()
    {
        walk_uses_demote(
            &child,
            parent_bare && child_idx == 0,
            block_id,
            stmt_idx,
            bare_load_uses,
            non_bare_load_uses,
            use_sites,
        );
    }
}

fn is_static_storage_base(expr: &SemanticExpression) -> bool {
    match &expr.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "load.unknown" && arguments.len() == 2 => {
            matches!(&arguments[1].kind, SemanticExpressionKind::Constant { .. })
                && match &arguments[0].kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name: meta, .. } => {
                        meta.as_ref().starts_with("metadata.type:")
                    }
                    _ => false,
                }
        }
        _ => false,
    }
}

fn is_address_or_string_slot(expr: &SemanticExpression) -> bool {
    is_interior_pointer(expr)
        || is_static_storage_base(expr)
        || matches!(
            &expr.kind,
            SemanticExpressionKind::Field {
                is_static: true,
                ..
            }
        )
        || (matches!(
            &expr.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            }
        ) && match &expr.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                key.name.as_ref() == "String" && key.namespace.as_ref() == "System"
            }
            _ => false,
        })
        || match &expr.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                is_address_or_string_slot(&arguments[1]) && is_address_or_string_slot(&arguments[2])
            }
            _ => false,
        }
}

fn contains_interior_pointer(expr: &SemanticExpression) -> bool {
    is_interior_pointer(expr)
        || match &expr.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                contains_interior_pointer(&arguments[1]) || contains_interior_pointer(&arguments[2])
            }
            _ => false,
        }
}

/// 判定局部 base_id 在候选 φ 地址 p_id 的任一定义点到任一使用点之间（不跨过 p_id 的再定义）均未被改写。
#[allow(clippy::too_many_arguments)]
fn is_local_invariant_for_phi(
    phi_id: i32,
    base_id: i32,
    single_defs: &IndexMap<i32, Arc<SemanticExpression>>,
    assign_counts: &IndexMap<i32, i32>,
    local_write_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    def_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    use_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    blocks_by_id: &IndexMap<i32, SemanticBlock>,
    preds: &IndexMap<i32, Vec<i32>>,
) -> bool {
    if single_defs.contains_key(&base_id) || assign_counts.get(&base_id).copied().unwrap_or(0) == 0
    {
        return true;
    }
    let Some(writes) = local_write_sites.get(&base_id) else {
        return true;
    };
    if writes.is_empty() {
        return true;
    }
    let (Some(p_defs), Some(p_uses)) = (def_sites.get(&phi_id), use_sites.get(&phi_id)) else {
        return false;
    };
    let def_blocks: IndexSet<i32> = p_defs.iter().map(|(b, _)| *b).collect();
    let mut fwd: IndexSet<i32> = IndexSet::new();
    let mut queue: VecDeque<i32> = VecDeque::new();
    for (d_block, _) in p_defs {
        if let Some(block) = blocks_by_id.get(d_block) {
            for succ in SemanticReachability::statement_successors(block) {
                if blocks_by_id.contains_key(&succ)
                    && fwd.insert(succ)
                    && !def_blocks.contains(&succ)
                {
                    queue.push_back(succ);
                }
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        let Some(block) = blocks_by_id.get(&cur) else {
            continue;
        };
        for succ in SemanticReachability::statement_successors(block) {
            if blocks_by_id.contains_key(&succ) && fwd.insert(succ) && !def_blocks.contains(&succ) {
                queue.push_back(succ);
            }
        }
    }
    // 逆向仅沿未重新定义 phi_id 的路径上溯：遇到定义块即止步，不绕回循环回边把下一轮的步进算进当前活跃区间。
    let mut bwd: IndexSet<i32> = IndexSet::new();
    for (u_block, _) in p_uses {
        if def_blocks.contains(u_block) {
            continue;
        }
        if let Some(incoming) = preds.get(u_block) {
            for pred in incoming {
                if bwd.insert(*pred) && !def_blocks.contains(pred) {
                    queue.push_back(*pred);
                }
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(incoming) = preds.get(&cur) {
            for pred in incoming {
                if bwd.insert(*pred) && !def_blocks.contains(pred) {
                    queue.push_back(*pred);
                }
            }
        }
    }
    let mut min_def_in_block: IndexMap<i32, usize> = IndexMap::new();
    for (d_block, d_idx) in p_defs {
        let entry = min_def_in_block.entry(*d_block).or_insert(*d_idx);
        if *d_idx < *entry {
            *entry = *d_idx;
        }
    }
    let mut max_use_in_block: IndexMap<i32, usize> = IndexMap::new();
    for (u_block, u_idx) in p_uses {
        let entry = max_use_in_block.entry(*u_block).or_insert(*u_idx);
        if *u_idx > *entry {
            *entry = *u_idx;
        }
    }
    for (w_block, w_idx) in writes {
        if fwd.contains(w_block) && bwd.contains(w_block) {
            return false;
        }
        if min_def_in_block
            .get(w_block)
            .is_some_and(|d_idx| w_idx > d_idx)
        {
            return false;
        }
        if max_use_in_block
            .get(w_block)
            .is_some_and(|u_idx| w_idx < u_idx)
        {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn stable_and_pure_address(
    phi_id: i32,
    expr: &SemanticExpression,
    single_defs: &IndexMap<i32, Arc<SemanticExpression>>,
    assign_counts: &IndexMap<i32, i32>,
    local_write_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    def_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    use_sites: &IndexMap<i32, Vec<(i32, usize)>>,
    blocks_by_id: &IndexMap<i32, SemanticBlock>,
    preds: &IndexMap<i32, Vec<i32>>,
) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expr.clone())))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. } => {
                true
            }
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => match &receiver.kind {
                SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Local { id, .. } => is_local_invariant_for_phi(
                    phi_id,
                    *id,
                    single_defs,
                    assign_counts,
                    local_write_sites,
                    def_sites,
                    use_sites,
                    blocks_by_id,
                    preds,
                ),
                _ => false,
            },
            SemanticExpressionKind::Local { id, .. } => is_local_invariant_for_phi(
                phi_id,
                *id,
                single_defs,
                assign_counts,
                local_write_sites,
                def_sites,
                use_sites,
                blocks_by_id,
                preds,
            ),
            SemanticExpressionKind::Unary { operator, .. } => matches!(
                operator.as_ref(),
                "cast" | "int_convert" | "zero_extend" | "sign_extend" | "to_pointer" | "!"
            ),
            SemanticExpressionKind::Binary { operator, .. } => matches!(
                operator.as_ref(),
                "+" | "-" | "==" | "!=" | "<" | "<=" | ">" | ">="
            ),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                is_static_storage_base(node)
                    || matches!(
                        name.as_ref(),
                        "ptr.add"
                            | "ptr.sub"
                            | "ptr.subtract"
                            | "arm64.store_writeback"
                            | "arm64.load_writeback"
                            | "arm64.address_writeback"
                            | "ssa.select"
                            | "cselect"
                    )
                    || name.as_ref().starts_with("arm64.condition.")
                    || name.as_ref().starts_with("metadata.type:")
            }
            _ => false,
        })
}

fn has_common_reference_displacement(arms: &[SemanticExpression]) -> bool {
    let mut shared_offset: Option<i64> = None;
    for arm in arms {
        let Some(offset) = try_ref_displacement(arm) else {
            return false;
        };
        match shared_offset {
            None => shared_offset = Some(offset),
            Some(shared) if shared != offset => return false,
            _ => {}
        }
    }
    shared_offset.is_some()
}

fn try_ref_displacement(expr: &SemanticExpression) -> Option<i64> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expr.kind
        && name.as_ref() == "ptr.add"
        && arguments.len() == 2
    {
        let (a, b) = (&arguments[0], &arguments[1]);
        if matches!(a.ty, TypeConstraint::ManagedReference { .. })
            && let Some(offset) = SemanticConstants::try_int64(b)
        {
            return Some(offset);
        }
        if matches!(b.ty, TypeConstraint::ManagedReference { .. })
            && let Some(offset) = SemanticConstants::try_int64(a)
        {
            return Some(offset);
        }
        return None;
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expr.kind
        && operator.as_ref() == "+"
    {
        if matches!(left.ty, TypeConstraint::ManagedReference { .. })
            && let Some(offset) = SemanticConstants::try_int64(right)
        {
            return Some(offset);
        }
        if matches!(right.ty, TypeConstraint::ManagedReference { .. })
            && let Some(offset) = SemanticConstants::try_int64(left)
        {
            return Some(offset);
        }
    }
    None
}

fn is_stack_pointer(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
}

fn is_frame_address(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            (is_stack_pointer(left)
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                || (is_stack_pointer(right)
                    && matches!(left.kind, SemanticExpressionKind::Constant { .. }))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            (is_stack_pointer(&arguments[0])
                && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
                || (is_stack_pointer(&arguments[1])
                    && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }))
        }
        _ => false,
    }
}

fn is_interior_pointer(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            if name.as_ref() == "ptr.add" {
                arguments
                    .iter()
                    .any(|p| matches!(p.ty, TypeConstraint::ManagedReference { .. }))
                    && arguments.iter().any(|p| {
                        SemanticConstants::try_int64(p).is_some_and(|o| o != 0)
                            || matches!(&p.kind, SemanticExpressionKind::Local { .. })
                                && matches!(p.ty, TypeConstraint::Integer { .. })
                    })
            } else if matches!(name.as_ref(), "ptr.subtract" | "ptr.sub") && arguments.len() == 2 {
                (matches!(arguments[0].ty, TypeConstraint::ManagedReference { .. })
                    || is_interior_pointer(&arguments[0]))
                    && SemanticConstants::try_int64(&arguments[1]).is_some_and(|o| o != 0)
            } else if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && arguments.len() == 2
            {
                matches!(arguments[0].ty, TypeConstraint::ManagedReference { .. })
                    && SemanticConstants::try_int64(&arguments[1]).is_some_and(|o| o != 0)
            } else {
                false
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            if operator.as_ref() == "+" {
                (matches!(left.ty, TypeConstraint::ManagedReference { .. })
                    && (SemanticConstants::try_int64(right).is_some_and(|o| o != 0)
                        || matches!(&right.kind, SemanticExpressionKind::Local { .. })
                            && matches!(right.ty, TypeConstraint::Integer { .. })))
                    || (matches!(right.ty, TypeConstraint::ManagedReference { .. })
                        && (SemanticConstants::try_int64(left).is_some_and(|o| o != 0)
                            || matches!(&left.kind, SemanticExpressionKind::Local { .. })
                                && matches!(left.ty, TypeConstraint::Integer { .. })))
            } else if operator.as_ref() == "-" {
                (matches!(left.ty, TypeConstraint::ManagedReference { .. })
                    || is_interior_pointer(left))
                    && SemanticConstants::try_int64(right).is_some_and(|o| o != 0)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn is_element_address(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Binary { operator, left, right } if operator.as_ref() == "+"
        && ((ManagedArrayType::is_array(&left.ty) && is_scaled_index(right))
            || (ManagedArrayType::is_array(&right.ty) && is_scaled_index(left))))
}

fn is_scaled_index(expression: &SemanticExpression) -> bool {
    (matches!(&expression.kind, SemanticExpressionKind::Binary { operator, left, right }
        if matches!(operator.as_ref(), "*" | "<<")
            && (SemanticConstants::try_int64(right).is_some()
                || SemanticConstants::try_int64(left).is_some())))
        || (matches!(&expression.kind, SemanticExpressionKind::Local { .. })
            && matches!(expression.ty, TypeConstraint::Integer { .. }))
}
