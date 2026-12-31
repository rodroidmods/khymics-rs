//! Port of `Khymics.Decompiler/Semantics/UnreadValueLocalStores.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::object_header_load::try_i64;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_substitution::SemanticSubstitution;

/// 写目的操作数：`store.unknown(v, d[, k])`、`store.compound(v, d[, k])`、`store.compound(a, b, d[, k])`。
pub fn destination(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    match arguments.len() {
        2 => Some(Arc::new(arguments[1].clone())),
        3 => {
            if SemanticConstants::try_int64(&arguments[2]).is_some() {
                Some(Arc::new(arguments[1].clone()))
            } else if name.as_ref() == "store.compound" {
                Some(Arc::new(arguments[2].clone()))
            } else {
                None
            }
        }
        4 if name.as_ref() == "store.compound"
            && SemanticConstants::try_int64(&arguments[3]).is_some() =>
        {
            Some(Arc::new(arguments[2].clone()))
        }
        _ => None,
    }
}

/// 写进一颗再没人读的值局部。
pub struct UnreadValueLocalStores;

impl UnreadValueLocalStores {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        // 按引用约定，定义是地址运算、或是堆 / 静态存储上的存储表达式的局部是那处存储的地址。
        let mut aliases: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && is_memory_alias(value)
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    aliases.insert(*id);
                }
            }
        }
        // 候选：(block, index) -> local id
        let mut candidates: IndexMap<(i32, usize), i32> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    continue;
                }
                let Some(dest) = destination(statement) else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &dest.kind else {
                    continue;
                };
                let ok_ty = matches!(dest.ty, TypeConstraint::ManagedValue { .. })
                    || matches!(&dest.ty, TypeConstraint::Integer { width, .. } if *width <= 32);
                if !ok_ty || aliases.contains(id) {
                    continue;
                }
                let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                else {
                    continue;
                };
                if arguments
                    .iter()
                    .all(|a| SemanticSubstitution::cannot_throw(a))
                {
                    candidates.insert((block.id, index), *id);
                }
            }
        }
        if candidates.is_empty() {
            return method;
        }
        let mut read: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let roots: Vec<Arc<SemanticExpression>> = if candidates
                    .contains_key(&(block.id, index))
                    && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                {
                    // 按结构排除目的操作数：destination 的元素下标
                    let dest_idx = destination_index(statement);
                    arguments
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| Some(*i) != dest_idx)
                        .map(|(_, a)| Arc::new(a.clone()))
                        .collect()
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                {
                    vec![value.clone()]
                } else {
                    SemanticExpressionWalk::roots(statement)
                };
                let _ = dest_ptr_unused();
                for root in roots {
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            read.insert(*id);
                        }
                    }
                }
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| {
                    !candidates
                        .get(&(block.id, *index))
                        .is_some_and(|local| !read.contains(local))
                })
                .map(|(_, s)| s.clone())
                .collect();
            if kept.len() != block.statements.len() {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }
}

fn dest_ptr_unused() {}

fn destination_index(statement: &SemanticStatement) -> Option<usize> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    match arguments.len() {
        2 => Some(1),
        3 => {
            if SemanticConstants::try_int64(&arguments[2]).is_some() {
                Some(1)
            } else if name.as_ref() == "store.compound" {
                Some(2)
            } else {
                None
            }
        }
        4 if name.as_ref() == "store.compound"
            && SemanticConstants::try_int64(&arguments[3]).is_some() =>
        {
            Some(2)
        }
        _ => None,
    }
}

/// 这个定义式说的是一处内存（局部经它访存时就是那处的地址）。
fn is_memory_alias(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            )
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            matches!(
                left.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            ) || matches!(
                right.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )
        }
        SemanticExpressionKind::ArrayElement { .. } => true,
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            let mut current: &SemanticExpression = receiver;
            while let SemanticExpressionKind::Field {
                receiver: Some(inner),
                is_static: false,
                ..
            } = &current.kind
            {
                if !matches!(current.ty, TypeConstraint::ManagedValue { .. }) {
                    break;
                }
                current = inner;
            }
            !matches!(
                &current.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) || !matches!(current.ty, TypeConstraint::ManagedValue { .. })
        }
        _ => false,
    }
}

/// 拷贝点把定义抄了过去：`x0 = sp` 成了 `x0 = 入口 sp - 224`。换回帧根局部。
pub struct FrameRootCopies;

impl FrameRootCopies {
    pub fn restore(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let roots: Vec<i32> = definitions
            .iter()
            .filter_map(|(key, value)| {
                matches!(&value.kind, SemanticExpressionKind::Binary { operator, left, right }
                    if operator.as_ref() == "-"
                        && matches!(left.kind, SemanticExpressionKind::Unknown { .. })
                        && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                .then_some(*key)
            })
            .collect();
        if roots.is_empty() {
            return method;
        }
        let mut root: Option<Arc<SemanticExpression>> = None;
        'outer: for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value: _ } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id, preferred_name, ..
                    } = &target.kind
                    && preferred_name.as_deref() == Some("sp")
                    && roots.contains(id)
                {
                    root = Some(target.clone());
                    break 'outer;
                }
            }
        }
        let Some(root) = root else { return method };
        let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind else {
            return method;
        };
        let root_id = *root_id;
        let Some(definition) = definitions.get(&root_id).cloned() else {
            return method;
        };
        // definition: Unknown(rootReason) - rootAmount
        let (root_reason, root_amount) = match &definition.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                let reason = match &left.kind {
                    SemanticExpressionKind::Unknown { reason, .. } => reason.clone(),
                    _ => return method,
                };
                let amount = match SemanticConstants::try_int64(right) {
                    Some(v) => v,
                    None => return method,
                };
                (reason, amount)
            }
            _ => return method,
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let mut replaced = false;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && *id != root_id
                    && let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &value.kind
                    && operator.as_ref() == "-"
                    && let SemanticExpressionKind::Unknown { reason, .. } = &left.kind
                    && *reason == root_reason
                    && SemanticConstants::try_int64(right) == Some(root_amount)
                {
                    kept.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: root.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    replaced = true;
                    changed = true;
                }
                if !replaced {
                    kept.push(statement.clone());
                }
            }
            if changed {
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
        let result = if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        normalize_aligned_stack_or(result, &root)
    }
}

fn normalize_aligned_stack_or(
    method: SemanticMethod,
    sp_root: &SemanticExpression,
) -> SemanticMethod {
    let SemanticExpressionKind::Local { id: sp_id, .. } = &sp_root.kind else {
        return method;
    };
    let sp_id = *sp_id;
    let defs = SemanticDefinitions::collect(&method);
    let changed = std::cell::Cell::new(false);
    let mapped = khymics_core::ir::SemanticExpressionMap::map_method(&method, &|expr: Arc<
        SemanticExpression,
    >| {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
        else {
            return expr;
        };
        if operator.as_ref() != "|" {
            return expr;
        }
        let try_flip = |mask_expr: &SemanticExpression, base: &Arc<SemanticExpression>| -> bool {
            SemanticConstants::try_int64(mask_expr).is_some_and(|mask| {
                mask > 0 && mask < 16 && is_aligned_stack_base(base, mask, sp_id, &defs)
            })
        };
        if try_flip(right, left) || try_flip(left, right) {
            changed.set(true);
            let mut e = (*expr).clone();
            if let SemanticExpressionKind::Binary { operator: op, .. } = &mut e.kind {
                *op = Arc::from("+");
            }
            return Arc::new(e);
        }
        expr
    });
    if changed.get() { mapped } else { method }
}

fn is_aligned_stack_base(
    expr: &Arc<SemanticExpression>,
    mask: i64,
    sp_root_id: i32,
    defs: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut current: Arc<SemanticExpression> = expr.clone();
    let mut offset: i64 = 0;
    for _depth in 0..6 {
        match &current.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                if *id == sp_root_id
                    || preferred_name.as_deref() == Some("sp")
                    || preferred_name.as_deref() == Some("x29")
                {
                    return (offset & mask) == 0;
                }
                if let Some(def) = defs.get(id) {
                    current = def.clone();
                    continue;
                }
                return false;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(c) = SemanticConstants::try_int64(right) {
                    offset += c;
                    current = left.clone();
                    continue;
                }
                if let Some(lc) = SemanticConstants::try_int64(left) {
                    offset += lc;
                    current = right.clone();
                    continue;
                }
                return false;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if let Some(sc) = SemanticConstants::try_int64(right) {
                    offset -= sc;
                    current = left.clone();
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

// keep try_i64 referenced for destination compatibility (same helper as C# TryInt64 call sites use SemanticConstants)
#[allow(dead_code)]
fn _unused(_e: &SemanticExpression) -> Option<i64> {
    try_i64(_e)
}
