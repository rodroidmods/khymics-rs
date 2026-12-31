//! Port of `Khymics.Decompiler/Semantics/InterfaceLookupFastPathFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind,
};

use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IStaticFieldLookup;

const MAX_CHAIN: usize = 4;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）。
pub struct InterfaceLookupFastPathFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// libil2cpp 的 `GetInterfaceInvokeDataFromVTable` 内联快路径：判零分支直接接到慢路径，
/// 扫描循环没了来路，由可达性清掉。
pub struct InterfaceLookupFastPathFolding;

impl InterfaceLookupFastPathFolding {
    pub fn apply(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, layout).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    layout: Option<&dyn IStaticFieldLookup>,
) -> InterfaceLookupFastPathFoldingResult {
    let Some(layout) = layout else {
        return InterfaceLookupFastPathFoldingResult { method, folded: 0 };
    };
    let (Some(count), Some(table)) = (
        layout.interface_offsets_count_displacement(),
        layout.interface_offsets_displacement(),
    ) else {
        return InterfaceLookupFastPathFoldingResult { method, folded: 0 };
    };
    let definitions = SemanticDefinitions::collect(&method);
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let Some(last) = block.statements.last() else {
            continue;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            continue;
        };
        let in_block = in_block(condition, block, &definitions);
        let Some((klass, zero_when_true)) = zero_count_test(&in_block, &definitions, count) else {
            continue;
        };
        let (zero, other) = if zero_when_true {
            (*true_block, *false_block)
        } else {
            (*false_block, *true_block)
        };
        let Some(owner) = klass_owner(&klass, &definitions) else {
            continue;
        };
        if !reaches_slow_path(zero, &owner, &blocks, &definitions)
            || !scans_interface_table(other, &klass, &blocks, &definitions, table)
        {
            continue;
        }
        let mut statements: Vec<_> = block.statements[..block.statements.len() - 1].to_vec();
        statements.push(khymics_core::ir::SemanticStatement {
            kind: SemanticStatementKind::Branch { target_block: zero },
            evidence: last.evidence.clone(),
        });
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ),
        );
    }
    if rewritten.is_empty() {
        InterfaceLookupFastPathFoldingResult { method, folded: 0 }
    } else {
        let folded = rewritten.len() as i32;
        InterfaceLookupFastPathFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// 条件里的局部换成本块分支前对它的最后一次赋值；块里没赋过的不动。
fn in_block(
    condition: &Arc<SemanticExpression>,
    block: &SemanticBlock,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let _ = definitions;
    SemanticExpressionMap::map(condition.clone(), &|expression: Arc<SemanticExpression>| {
        let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
            return expression;
        };
        let prefix = &block.statements[..block.statements.len().saturating_sub(1)];
        for statement in prefix.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && target_id == id
            {
                return value.clone();
            }
        }
        expression
    })
}

/// `load(K, interface_offsets_count) == 0`（或 `!= 0`、取反）：K 与「为真时是不是计数为零」。
fn zero_count_test(
    condition: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    count: i64,
) -> Option<(Arc<SemanticExpression>, bool)> {
    let mut inverted = false;
    let mut current = condition.clone();
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
        if operator.as_ref() != "!" {
            break;
        }
        inverted = !inverted;
        current = operand.clone();
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    for (read, zero) in [(left, right), (right, left)] {
        if SemanticConstants::try_int64(zero) == Some(0)
            && let Some((klass, offset)) = load(read, definitions)
            && offset == count
        {
            return Some((klass, (operator.as_ref() == "==") != inverted));
        }
    }
    None
}

/// `load.unknown(base, offset)`（局部沿定义展开；单实参是位移 0）。
fn load(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = unwrap(&Arc::new(expression.clone()), definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" {
        return None;
    }
    match arguments.len() {
        1 => Some((Arc::new(arguments[0].clone()), 0)),
        2 => SemanticConstants::try_int64(&arguments[1])
            .map(|offset| (Arc::new(arguments[0].clone()), offset)),
        _ => None,
    }
}

fn klass_owner(
    klass: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    match load(klass, definitions) {
        Some((owner, 0)) => Some(owner),
        _ => None,
    }
}

/// 为零的一侧沿无条件跳转几块之内，有一次同一个对象上的接口 helper 调用（慢路径）。
fn reaches_slow_path(
    start: i32,
    owner: &Arc<SemanticExpression>,
    blocks: &IndexMap<i32, SemanticBlock>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut copies: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    let along = |expression: &Arc<SemanticExpression>,
                 copies: &IndexMap<i32, Arc<SemanticExpression>>| {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(value) = copies.get(id)
        {
            value.clone()
        } else {
            expression.clone()
        }
    };
    let mut current = start;
    for _ in 0..MAX_CHAIN {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { value, .. } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind
                && value.runtime_operation() == Some(RuntimeOperation::Interface)
                && arguments.len() == 3
                && same(
                    &along(&Arc::new(arguments[0].clone()), &copies),
                    owner,
                    definitions,
                )
            {
                return true;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                let mapped = along(value, &copies);
                copies.insert(*id, mapped);
            }
        }
        let Some(last) = block.statements.last() else {
            return false;
        };
        let SemanticStatementKind::Branch { target_block } = &last.kind else {
            return false;
        };
        current = *target_block;
    }
    false
}

/// 不为零的一侧几块之内读 `load(K, interfaceOffsets)`：确实是快路径的扫描。
fn scans_interface_table(
    start: i32,
    klass: &Arc<SemanticExpression>,
    blocks: &IndexMap<i32, SemanticBlock>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    table: i64,
) -> bool {
    let mut current = start;
    for _ in 0..MAX_CHAIN {
        let Some(block) = blocks.get(&current) else {
            return false;
        };
        let mut found = false;
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &node.kind
                    && name.as_ref() == "load.unknown"
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1]) == Some(table)
                    && same(&Arc::new(arguments[0].clone()), klass, definitions)
                {
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        if found {
            return true;
        }
        let Some(last) = block.statements.last() else {
            return false;
        };
        let SemanticStatementKind::Branch { target_block } = &last.kind else {
            return false;
        };
        current = *target_block;
    }
    false
}

fn same(
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut seen: IndexSet<i32> = IndexSet::new();
    let mut current = left.clone();
    for _ in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        seen.insert(*id);
        let Some(definition) = definitions.get(id) else {
            break;
        };
        current = definition.clone();
    }
    let mut current = right.clone();
    for _ in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        if seen.contains(id) {
            return true;
        }
        let Some(definition) = definitions.get(id) else {
            break;
        };
        current = definition.clone();
    }
    SemanticDefinitions::structurally_equal(&unwrap(left, definitions), &unwrap(right, definitions))
}

fn unwrap(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    for _ in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            break;
        };
        let Some(definition) = definitions.get(id) else {
            break;
        };
        current = definition.clone();
    }
    current
}
