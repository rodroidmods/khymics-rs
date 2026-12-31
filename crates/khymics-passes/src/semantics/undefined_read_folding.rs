//! Port of `Khymics.Decompiler/Semantics/UndefinedReadFolding.cs`.

use std::cell::Cell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// 基址在第 0 路的读类 intrinsic。
const READ_NAMES: [&str; 4] = [
    "load.unknown",
    "load.compound",
    "load.compound_part",
    "load.writeback",
];

/// 读一颗当时还没有定义的值：整条读落成该读结果类型的 `Default`。
pub struct UndefinedReadFolding;

impl UndefinedReadFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

/// C# `UndefinedReadFoldingResult` 形状（内部；公开 `apply` 保持既有签名）。
pub struct UndefinedReadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub fn apply_result(method: SemanticMethod) -> UndefinedReadFoldingResult {
    // 「唯一定义是 Default」只在之后没有别的途径改写它时才说明它没定义。
    let mutated = mutated_in_place(&method);
    let mut definitions: IndexMap<i32, Arc<SemanticExpression>> =
        SemanticDefinitions::collect_seeing_through_copies(&method)
            .into_iter()
            .filter(|(key, _)| !mutated.contains(key))
            .collect();
    let _ = &mut definitions;
    let mut undefined = never_assigned(&method);
    for id in &mutated {
        undefined.shift_remove(id);
    }
    for id in stored_into(&method) {
        undefined.shift_remove(&id);
    }
    let folded = Cell::new(0i32);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let before = folded.get();
        let statements: Vec<SemanticStatement> = block
            .statements
            .iter()
            .map(|statement| {
                SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    rewrite_expr(expression, &undefined, &definitions, &folded)
                })
            })
            .collect();
        let _ = before;
        rewritten.insert(
            block.id,
            SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ),
        );
    }
    let count = folded.get();
    if count == 0 {
        UndefinedReadFoldingResult { method, folded: 0 }
    } else {
        UndefinedReadFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded: count,
        }
    }
}

fn rewrite_expr(
    expression: Arc<SemanticExpression>,
    undefined: &IndexSet<i32>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    folded: &Cell<i32>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && READ_NAMES.contains(&name.as_ref())
        && !arguments.is_empty()
        && is_undefined_at(&arguments[0], undefined, definitions)
    {
        folded.set(folded.get() + 1);
        return Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        ));
    }
    expression
}

/// 三道判据都保守：本身是 Default/Uninitialized；全方法一处赋值都没有；唯一定义沿拷贝链是 Default/Uninitialized。
fn is_undefined_at(
    expression: &SemanticExpression,
    undefined: &IndexSet<i32>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let mut current = Arc::new(expression.clone());
    for _ in 0..6 {
        if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "Default" || name.as_ref() == "Uninitialized")
        {
            return true;
        }
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return false;
        };
        if undefined.contains(id) {
            return true;
        }
        let Some(definition) = definitions.get(id) else {
            return false;
        };
        if Arc::ptr_eq(definition, &current) {
            return false;
        }
        current = definition.clone();
    }
    false
}

/// 不经整颗赋值就被改写的局部：逐字段写的根、按引用实参、值类型实例调用的接收者。
fn mutated_in_place(method: &SemanticMethod) -> IndexSet<i32> {
    let mut mutated: IndexSet<i32> = SemanticDefinitions::by_ref_arguments(method, None)
        .iter()
        .copied()
        .collect();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && !matches!(target.kind, SemanticExpressionKind::Local { .. })
            {
                let mut root = target.clone();
                while let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &root.kind
                {
                    root = receiver.clone();
                }
                if let SemanticExpressionKind::Local { id, .. } = &root.kind {
                    mutated.insert(*id);
                }
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } = &expr.kind
                    && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                {
                    mutated.insert(*id);
                }
            }
        }
    }
    mutated
}

/// 访存写的地址路上直接出现的局部：写进的是它的存储（值那一路不算）。
fn stored_into(method: &SemanticMethod) -> IndexSet<i32> {
    let mut stored = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
                continue;
            };
            if arguments.len() < 2 {
                continue;
            }
            for operand in &arguments[1..] {
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    stored.insert(*id);
                }
            }
        }
    }
    stored
}

fn never_assigned(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            for expr in SemanticExpressionWalk::all(Some(target)) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                    assigned.insert(*id);
                }
            }
        }
    }
    let mut undefined = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && !assigned.contains(id)
                {
                    undefined.insert(*id);
                }
            }
        }
    }
    undefined
}
