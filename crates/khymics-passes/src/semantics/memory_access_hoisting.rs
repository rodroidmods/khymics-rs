//! Port of `Khymics.Decompiler/Semantics/MemoryAccessHoisting.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::register_lanes::LOAD as REGISTER_LANE_LOAD;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;

/// C# `{struct}Result`（`SemanticMethod Method, int Hoisted`）— 内部；公开 `apply` 保持既有签名。
pub struct MemoryAccessHoistingResult {
    pub method: SemanticMethod,
    pub hoisted: i32,
}

/// 地址先算好、中间插进寄存器步进、再访存：把访存提到改写地址定义所读局部的语句之前；
/// 提不上去时反过来把步进沉到访存之后。
pub struct MemoryAccessHoisting;

impl MemoryAccessHoisting {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> MemoryAccessHoistingResult {
    let single_defs = SemanticDefinitions::collect(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut hoisted = 0i32;
    for block in &method.blocks {
        // 访存在块中间抛出时，落地点看得到排在它前面的那些赋值。
        if !block.exception_successors.is_empty() {
            continue;
        }
        let mut statements: Option<Vec<SemanticStatement>> = None;
        let mut use_index = 0usize;
        loop {
            let count = statements
                .as_ref()
                .map(|s| s.len())
                .unwrap_or(block.statements.len());
            if use_index >= count {
                break;
            }
            let current_at =
                |statements: &Option<Vec<SemanticStatement>>, i: usize| -> SemanticStatement {
                    statements
                        .as_ref()
                        .map(|s| s[i].clone())
                        .unwrap_or_else(|| block.statements[i].clone())
                };
            if chain_roots(&current_at(&statements, use_index)).is_empty() {
                use_index += 1;
                continue;
            }
            let current: Vec<SemanticStatement> = statements
                .clone()
                .unwrap_or_else(|| block.statements.to_vec());
            let writes = writes_map(&current);
            if address_of(&current[use_index]).is_some()
                && let Some(target) = hoist_target(&current, use_index, &writes, &single_defs)
            {
                let list = statements.get_or_insert_with(|| block.statements.to_vec());
                let access = list.remove(use_index);
                list.insert(target, access);
            } else if let Some(sunk) = sunk_steps(&current, use_index, &writes, &single_defs) {
                statements = Some(sunk);
            } else {
                use_index += 1;
                continue;
            }
            hoisted += 1;
            use_index += 1;
        }
        if let Some(list) = statements {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    list,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if hoisted == 0 {
        MemoryAccessHoistingResult { method, hoisted: 0 }
    } else {
        MemoryAccessHoistingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            hoisted,
        }
    }
}

fn writes_map(statements: &[SemanticStatement]) -> IndexMap<i32, Vec<usize>> {
    let mut writes: IndexMap<i32, Vec<usize>> = IndexMap::new();
    for (index, statement) in statements.iter().enumerate() {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            writes.entry(*id).or_default().push(index);
        }
    }
    writes
}

/// 访存顺着定义链往回看：链上任何一环读的局部在那一环定义之后、访存之前被改写的位置。
fn chain_clobbers(
    statements: &[SemanticStatement],
    use_index: usize,
    writes: &IndexMap<i32, Vec<usize>>,
    single_defs: &IndexMap<i32, Arc<SemanticExpression>>,
) -> IndexSet<usize> {
    let mut clobbers: IndexSet<usize> = IndexSet::new();
    let mut visited: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<(i32, i64)> = Vec::new();
    for root in chain_roots(&statements[use_index]) {
        pending.push((root, use_index as i64));
    }
    while let Some((local, before)) = pending.pop() {
        if visited.len() >= 16 || !visited.insert(local) {
            continue;
        }
        let (defined_value, after_index): (Arc<SemanticExpression>, i64) = if before > 0
            && let Some(sites) = writes.get(&local)
            && let Some(definition) = before_site(sites, before as usize)
        {
            let SemanticStatementKind::Assign { value, .. } = &statements[definition].kind else {
                continue;
            };
            (value.clone(), definition as i64)
        } else if !writes.contains_key(&local) {
            let Some(cross_block) = single_defs.get(&local) else {
                continue;
            };
            (cross_block.clone(), -1)
        } else {
            continue;
        };
        for read in locals_of(&defined_value) {
            if let Some(read_sites) = writes.get(&read) {
                let start = if after_index < 0 {
                    0
                } else {
                    match read_sites.binary_search(&(after_index as usize)) {
                        Ok(at) => at + 1,
                        Err(at) => at,
                    }
                };
                for &site in &read_sites[start..] {
                    if site < use_index {
                        clobbers.insert(site);
                    } else {
                        break;
                    }
                }
            }
            pending.push((read, if after_index < 0 { 0 } else { after_index }));
        }
    }
    clobbers
}

/// 第 `use_index` 句是访存、要提到哪一句之前；不用提或提不了时为 None。
fn hoist_target(
    statements: &[SemanticStatement],
    use_index: usize,
    writes: &IndexMap<i32, Vec<usize>>,
    single_defs: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<usize> {
    let clobbers = chain_clobbers(statements, use_index, writes, single_defs);
    if clobbers.is_empty() {
        return None;
    }
    let from = *clobbers.iter().min()?;
    let access = &statements[use_index];
    let access_reads: IndexSet<i32> = match &access.kind {
        SemanticStatementKind::Assign { value, .. } => locals_of(value),
        _ => SemanticExpressionWalk::roots(access)
            .iter()
            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            .flat_map(|node| locals_of(&node).into_iter().collect::<Vec<_>>())
            .collect(),
    };
    let access_target = match &access.kind {
        SemanticStatementKind::Assign { target, .. } => match &target.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        },
        _ => None,
    };
    for index in from..use_index {
        let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: written, .. } = &target.kind else {
            return None;
        };
        if !is_register_only(value)
            || access_reads.contains(written)
            || access_target
                .is_some_and(|result| result == *written || locals_of(value).contains(&result))
        {
            return None;
        }
    }
    Some(from)
}

/// 提不上去（中间隔着访存）时反过来：把步进沉到访存之后。
fn sunk_steps(
    statements: &[SemanticStatement],
    use_index: usize,
    writes: &IndexMap<i32, Vec<usize>>,
    single_defs: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Vec<SemanticStatement>> {
    let clobbers = chain_clobbers(statements, use_index, writes, single_defs);
    if clobbers.is_empty() {
        return None;
    }
    if matches!(
        statements[use_index].kind,
        SemanticStatementKind::Return { .. }
            | SemanticStatementKind::Branch { .. }
            | SemanticStatementKind::ConditionalBranch { .. }
            | SemanticStatementKind::IndirectBranch { .. }
            | SemanticStatementKind::Throw { .. }
    ) {
        return None;
    }
    let mut result: Vec<SemanticStatement> = statements.to_vec();
    let mut access = use_index;
    let mut steps: Vec<usize> = clobbers.iter().copied().collect();
    steps.sort_unstable_by(|a, b| b.cmp(a));
    for step in steps {
        let (stepped, value) = match &result[step].kind {
            SemanticStatementKind::Assign { target, value } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => (*id, value.clone()),
                _ => return None,
            },
            _ => return None,
        };
        if !is_register_only(&value) {
            return None;
        }
        let operands = locals_of(&value);
        for index in step + 1..=access {
            let crossed = &result[index];
            let crossed_locals: IndexSet<i32> = SemanticExpressionWalk::roots(crossed)
                .iter()
                .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                .flat_map(|node| locals_of(&node).into_iter().collect::<Vec<_>>())
                .collect();
            if crossed_locals.contains(&stepped) {
                return None;
            }
            if let SemanticStatementKind::Assign { target, .. } = &crossed.kind
                && let SemanticExpressionKind::Local { id: written, .. } = &target.kind
                && (*written == stepped || operands.contains(written))
            {
                return None;
            }
            let by_ref: Vec<i32> = SemanticExpressionWalk::roots(crossed)
                .iter()
                .flat_map(|root| SemanticFlow::by_ref_locals(root))
                .collect();
            if by_ref.iter().any(|id| operands.contains(id)) {
                return None;
            }
        }
        let moved = result.remove(step);
        result.insert(access, moved);
        access -= 1;
    }
    Some(result)
}

fn before_site(sites: &[usize], index: usize) -> Option<usize> {
    match sites.binary_search(&index) {
        Ok(at) => at.checked_sub(1).map(|p| sites[p]),
        Err(at) => at.checked_sub(1).map(|p| sites[p]),
    }
}

fn chain_roots(statement: &SemanticStatement) -> IndexSet<i32> {
    let mut roots: IndexSet<i32> = address_of(statement)
        .map(|address| locals_of(&address))
        .unwrap_or_default();
    for root in SemanticExpressionWalk::roots(statement) {
        for node in SemanticExpressionWalk::all(Some(&root)) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
                && (name.as_ref() == "load.compound_part" || name.as_ref() == REGISTER_LANE_LOAD)
                && !arguments.is_empty()
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            {
                roots.insert(*id);
            }
        }
    }
    roots
}

/// 访存的地址操作数：写是有位移常数时的倒数第二个实参、否则最后一个；读是 `load.*` 的第一个实参。
fn address_of(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { arguments, .. } if arguments.len() >= 2 => {
            if SemanticConstants::try_int64(arguments.last()?).is_some() && arguments.len() >= 3 {
                Some(Arc::new(arguments[arguments.len() - 2].clone()))
            } else {
                Some(Arc::new(arguments.last()?.clone()))
            }
        }
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref().starts_with("load.")
                && name.as_ref() != "load.compound_part"
                && name.as_ref() != REGISTER_LANE_LOAD
                && !arguments.is_empty()
            {
                Some(Arc::new(arguments[0].clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn locals_of(expression: &SemanticExpression) -> IndexSet<i32> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .collect()
}

/// 只在寄存器上算：常量、形参、局部与它们的运算，指针加减、选择、条件码，以及不碰内存的 arm64 指令。
fn is_register_only(value: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
        .iter()
        .all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if is_register_intrinsic(name))
        })
}

fn is_register_intrinsic(name: &str) -> bool {
    name == "ptr.add"
        || name == "ptr.subtract"
        || name == "ssa.select"
        || name.starts_with("condition.")
        || (SemanticValueStability::is_register_only_arm64_intrinsic(name)
            && !name.starts_with("arm64.ld")
            && !name.ends_with("_writeback"))
}
