//! Port of `Khymics.Decompiler/Semantics/StoreDemandedBytesFolding.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

const MAXIMUM_DEPTH: usize = 8;

/// 一次写只写值的低 W 字节。沿块里只为拼字节的定义往回找，写下去的那几个字节如果整段来自某一个局部的低位，
/// 写的值就换成那个局部；绕过之后没人用的拼字节定义删掉。
pub struct StoreDemandedBytesFolding;

impl StoreDemandedBytesFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut bypassed: HashSet<i32> = HashSet::new();
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if let Some(rewritten) = rewrite(block, &mut bypassed) {
                blocks.insert(block.id, rewritten);
            }
        }
        if blocks.is_empty() {
            return method;
        }
        let kept = SemanticReachability::keep_reachable(&method, &blocks);
        remove_dead_packing(kept, &bypassed)
    }
}

fn rewrite(block: &SemanticBlock, bypassed: &mut HashSet<i32>) -> Option<SemanticBlock> {
    // 块里每个局部到这一句为止最后一次赋值的位置和值。
    let mut last: IndexMap<i32, (usize, Arc<SemanticExpression>)> = IndexMap::new();
    let mut statements: Option<Vec<SemanticStatement>> = None;
    for index in 0..block.statements.len() {
        let statement = &block.statements[index];
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width: width,
            value_count: values,
            ..
        } = &statement.kind
            && name.as_ref() == "store.unknown"
            && *width > 0
            && (*values == 1 || *values == 2)
            && width % values == 0
        {
            let lane_bytes = width / values;
            if matches!(lane_bytes, 1 | 2 | 4 | 8) {
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut changed = false;
                for lane in 0..*values as usize {
                    if let SemanticExpressionKind::Local { id: carried_id, .. } =
                        &arguments[lane].kind
                        && let Some((def_index, def_value)) = last.get(carried_id).cloned()
                        && is_packing(&def_value)
                        && let Some(picked) =
                            pick(&def_value, 0, lane_bytes * 8, def_index, &last, bypassed, 0)
                        && !matches!(&picked.kind, SemanticExpressionKind::Local { id, .. } if id == carried_id)
                    {
                        bypassed.insert(*carried_id);
                        new_arguments[lane] = (*picked).clone();
                        changed = true;
                    }
                }
                if changed {
                    let list = statements.get_or_insert_with(|| block.statements.to_vec());
                    if let SemanticStatementKind::StoreIntrinsic {
                        arguments: args, ..
                    } = &mut list[index].kind
                    {
                        *args = Arc::from(new_arguments);
                    }
                }
                let _ = &statement;
            }
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            last.insert(*id, (index, value.clone()));
        }
    }
    statements.map(|list| {
        SemanticBlock::with_exception_successors(block.id, list, block.exception_successors.clone())
    })
}

/// `expression`（在第 `at` 句求值）的第 `offset` 位起 `bits` 位正好是某个局部 / 形参 / 常量的低位时给出它。
#[allow(clippy::too_many_arguments)]
fn pick(
    expression: &SemanticExpression,
    offset: i32,
    bits: i32,
    at: usize,
    last: &IndexMap<i32, (usize, Arc<SemanticExpression>)>,
    bypassed: &mut HashSet<i32>,
    depth: usize,
) -> Option<Arc<SemanticExpression>> {
    if depth > MAXIMUM_DEPTH || offset < 0 || bits <= 0 {
        return None;
    }
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if let Some((def_index, def_value)) = last.get(id) {
                if *def_index > at {
                    return None;
                }
                if is_packing(def_value)
                    && let Some(inner) = pick(
                        def_value,
                        offset,
                        bits,
                        *def_index,
                        last,
                        bypassed,
                        depth + 1,
                    )
                {
                    bypassed.insert(*id);
                    return Some(inner);
                }
            }
            // 选中的局部比要的位窄时不换。
            if offset != 0 {
                return None;
            }
            match width_of(&expression.ty) {
                Some(local_width) if local_width < bits => None,
                _ => Some(Arc::new(expression.clone())),
            }
        }
        SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. } => {
            if offset == 0 {
                Some(Arc::new(expression.clone()))
            } else {
                None
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "arm64.bfi" && arguments.len() == 4 => {
            let lsb = SemanticConstants::try_int64(&arguments[2])?;
            let field = SemanticConstants::try_int64(&arguments[3])?;
            // ARM ARM BFI：第 lsb 到 lsb+width-1 位来自源的低位，其余位原样是目的寄存器的。
            if offset as i64 >= lsb && offset as i64 + bits as i64 <= lsb + field {
                pick(
                    &arguments[1],
                    offset - lsb as i32,
                    bits,
                    at,
                    last,
                    bypassed,
                    depth + 1,
                )
            } else if offset as i64 + bits as i64 <= lsb || offset as i64 >= lsb + field {
                pick(&arguments[0], offset, bits, at, last, bypassed, depth + 1)
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if operator.as_ref() == ">>u" => {
            let shift = SemanticConstants::try_int64(right)?;
            if !(shift > 0 && shift < 64) {
                return None;
            }
            match width_of(&expression.ty) {
                Some(shifted_width) if offset + bits > shifted_width - shift as i32 => None,
                _ => pick(
                    left,
                    offset + shift as i32,
                    bits,
                    at,
                    last,
                    bypassed,
                    depth + 1,
                ),
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if operator.as_ref() == "<<" => {
            let shift = SemanticConstants::try_int64(right)?;
            if !(shift > 0 && shift < 64) || offset < shift as i32 {
                return None;
            }
            pick(
                left,
                offset - shift as i32,
                bits,
                at,
                last,
                bypassed,
                depth + 1,
            )
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if operator.as_ref() == "&" => {
            let mask = SemanticConstants::try_int64(right)?;
            if covers(mask as u64, offset, bits) {
                pick(left, offset, bits, at, last, bypassed, depth + 1)
            } else {
                None
            }
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if matches!(operator.as_ref(), "truncate" | "zero_extend") => {
            let converted_width = width_of(&expression.ty)?;
            if offset + bits > converted_width {
                return None;
            }
            if operator.as_ref() != "truncate" {
                match width_of(&operand.ty) {
                    Some(operand_width) if offset + bits > operand_width => return None,
                    _ => {}
                }
            }
            pick(operand, offset, bits, at, last, bypassed, depth + 1)
        }
        _ => None,
    }
}

/// 只为拼 / 拆字节的定义：没有读、没有调用，操作数是局部、形参、常量或同类运算。
fn is_packing(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            name.as_ref() == "arm64.bfi"
                && arguments.len() == 4
                && matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. })
                && matches!(arguments[3].kind, SemanticExpressionKind::Constant { .. })
                && is_packing_operand(&arguments[0])
                && is_packing_operand(&arguments[1])
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } => {
            matches!(operator.as_ref(), ">>u" | "<<" | "&")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && is_packing_operand(left)
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } => matches!(operator.as_ref(), "truncate" | "zero_extend") && is_packing_operand(operand),
        _ => false,
    }
}

fn is_packing_operand(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
    ) || is_packing(expression)
}

fn covers(mask: u64, offset: i32, bits: i32) -> bool {
    let wanted = if bits >= 64 {
        u64::MAX
    } else {
        ((1u64 << bits) - 1) << offset
    };
    offset + bits <= 64 && (mask & wanted) == wanted
}

fn width_of(ty: &TypeConstraint) -> Option<i32> {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 0 => Some(*width),
        _ => None,
    }
}

/// 绕过之后没人再读的拼字节定义删掉，被它们用到的局部的计数随之减掉，一直删到不动。
fn remove_dead_packing(method: SemanticMethod, bypassed: &HashSet<i32>) -> SemanticMethod {
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for local in reads(statement) {
                *uses.entry(local).or_insert(0) += 1;
            }
        }
    }
    let mut dead: IndexSet<(i32, usize)> = IndexSet::new();
    let mut removed = true;
    while removed {
        removed = false;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if dead.contains(&(block.id, index)) {
                    continue;
                }
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if !bypassed.contains(id)
                    || uses.get(id).copied().unwrap_or(0) != 0
                    || !is_packing(value)
                {
                    continue;
                }
                dead.insert((block.id, index));
                for local in reads(statement) {
                    if let Some(count) = uses.get_mut(&local) {
                        *count -= 1;
                    }
                }
                removed = true;
            }
        }
    }
    if dead.is_empty() {
        return method;
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        if dead.iter().any(|(bid, _)| *bid == block.id) {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !dead.contains(&(block.id, *index)))
                .map(|(_, stmt)| stmt.clone())
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    SemanticReachability::keep_reachable(&method, &rewritten)
}

/// 一句读到的局部（赋值目标本身不算读）。
fn reads(statement: &SemanticStatement) -> Vec<i32> {
    let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => vec![value.clone()],
        _ => SemanticExpressionWalk::roots(statement),
    };
    let mut result = Vec::new();
    for root in &roots {
        for expr in SemanticExpressionWalk::all(Some(root)) {
            if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                result.push(*id);
            }
        }
    }
    result
}
