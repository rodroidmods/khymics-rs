//! Port of `Khymics.Decompiler/Semantics/ShadowedStoreNarrowing.cs`.

use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// 一次写的尾巴随即被同一基址上的下一次写盖掉：`stur x24, [x0, #20]; str d0, [x0, #24]`。clang 把「整颗拷贝再改一个字段」的 memcpy
/// 裁成按活字节搬，裁出来的块常常跨过字段边界（这里是 4 字节填充加上 double 的低半，而 double 马上整颗重写）。
/// 被盖掉的那几个字节谁也看不见，这次写的访问宽度只算头上那截（同一块里、两次写之间没有调用和读）。
/// 判据只看基址、位移和访问宽度。
pub struct ShadowedStoreNarrowing;

impl ShadowedStoreNarrowing {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..block.statements.len() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, access_width, ..
                } = &block.statements[index].kind
                    && name.as_ref() == "store.unknown"
                    && *access_width > 0
                    && let Some((root, offset)) = address(&block.statements[index])
                    && let Some(live) =
                        live_width(&block.statements, index, &root, offset, *access_width)
                {
                    if let SemanticStatementKind::StoreIntrinsic { .. } =
                        &mut statements[index].kind
                    {
                        // rebuild below
                    }
                    let mut stmt = statements[index].clone();
                    if let SemanticStatementKind::StoreIntrinsic {
                        access_width: w, ..
                    } = &mut stmt.kind
                    {
                        *w = live;
                    }
                    statements[index] = stmt;
                    changed = true;
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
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

/// 往下走到盖住 [offset, offset + width) 尾部的那次写，给出头上没被盖住的字节数。先碰到调用或读就没有答案。
fn live_width(
    statements: &[SemanticStatement],
    index: usize,
    root: &Arc<SemanticExpression>,
    offset: i64,
    width: i32,
) -> Option<i32> {
    for next in index + 1..statements.len() {
        let statement = &statements[next];
        if matches!(
            statement.kind,
            SemanticStatementKind::Throw { .. } | SemanticStatementKind::MemoryFence { .. }
        ) {
            return None;
        }
        let mut reads_or_calls = false;
        for node_arc in SemanticExpressionWalk::roots(statement) {
            for node in SemanticExpressionWalk::all(Some(&node_arc)) {
                if reads_or_calls_expr(&node) {
                    reads_or_calls = true;
                    break;
                }
            }
            if reads_or_calls {
                break;
            }
        }
        if reads_or_calls {
            return None;
        }
        // 中间若改写了 root 所依赖的任何局部（如 `x0 = x0 + 8`），后续写目标已不再是同一个地址！
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id: written, .. } = &target.kind
            && SemanticExpressionWalk::all(Some(root)).iter().any(
                |n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if id == written),
            )
        {
            return None;
        }
        if let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
            && (name.as_ref() == "store.unknown" || name.as_ref() == "store.compound")
            && *access_width > 0
            && let Some((later_root, later_offset)) = address(statement)
            && SemanticDefinitions::structurally_equal(&later_root, root)
            && later_offset > offset
            && later_offset < offset + width as i64
            && later_offset + *access_width as i64 >= offset + width as i64
        {
            return Some((later_offset - offset) as i32);
        }
    }
    None
}

fn reads_or_calls_expr(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Call { .. }
        | SemanticExpressionKind::NewObject { .. }
        | SemanticExpressionKind::NewArray { .. }
        | SemanticExpressionKind::Field { .. }
        | SemanticExpressionKind::ArrayElement { .. }
        | SemanticExpressionKind::Unknown { .. }
        | SemanticExpressionKind::Dereference { .. }
        | SemanticExpressionKind::AddressOf { .. } => true,
        SemanticExpressionKind::Unary { operator, .. } => {
            matches!(operator.as_ref(), "++" | "--" | "post++" | "post--")
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            name.as_ref().starts_with("call.") || name.as_ref().starts_with("load.")
        }
        _ => false,
    }
}

/// 写目的操作数的下标（`UnreadValueLocalStores.Destination` 的索引版）：
/// `store.unknown(v, d[, k])`、`store.compound(v, d[, k])`、`store.compound(a, b, d[, k])`。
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

fn address(statement: &SemanticStatement) -> Option<(Arc<SemanticExpression>, i64)> {
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return None;
    };
    let dest = destination_index(statement)?;
    let root = Arc::new(arguments[dest].clone());
    if dest == arguments.len() - 1 {
        Some((root, 0))
    } else {
        SemanticConstants::try_int64(arguments.last()?).map(|offset| (root, offset))
    }
}
