//! Port of `Khymics.Decompiler/Semantics/ReturnJoinFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）。
pub struct ReturnJoinFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone)]
struct ReturnedLocal {
    id: i32,
    cast: Option<Arc<SemanticExpression>>,
}

impl ReturnedLocal {
    fn wrap(&self, value: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &self.cast {
            None => value,
            Some(cast) => {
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
                } = &cast.kind
                else {
                    return value;
                };
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(vec![(*value).clone()]),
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
                    cast.ty.clone(),
                    cast.evidence.clone(),
                ))
            }
        }
    }
}

/// 把「两臂给同一个局部赋返回值，再跳进只 return 它的汇合块」收成各臂直接 return。
pub struct ReturnJoinFolding;

impl ReturnJoinFolding {
    pub fn apply(method: SemanticMethod) -> ReturnJoinFoldingResult {
        let returned = return_only_locals(&method);
        let return_blocks = return_only_blocks(&method);
        let unread = collect_unread_locals(&method);
        if returned.is_empty() && return_blocks.is_empty() {
            return ReturnJoinFoldingResult { method, folded: 0 };
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let next = try_sink(block, &returned).or_else(|| {
                try_sink_unused_constructed_value(
                    block,
                    &method.return_type,
                    &return_blocks,
                    &returned,
                    &unread,
                )
            });
            if let Some(next) = next {
                folded += 1;
                rewritten.insert(block.id, next);
            }
        }
        if folded == 0 {
            ReturnJoinFoldingResult { method, folded: 0 }
        } else {
            ReturnJoinFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }
}

fn return_only_locals(method: &SemanticMethod) -> IndexMap<i32, ReturnedLocal> {
    let mut result: IndexMap<i32, ReturnedLocal> = IndexMap::new();
    for block in &method.blocks {
        if block.statements.len() != 1 {
            continue;
        }
        let SemanticStatementKind::Return { value: Some(value) } = &block.statements[0].kind else {
            continue;
        };
        let returned = match &value.kind {
            SemanticExpressionKind::Local { id, .. } => Some(ReturnedLocal {
                id: *id,
                cast: None,
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                    Some(ReturnedLocal {
                        id: *id,
                        cast: Some(value.clone()),
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(returned) = returned {
            result.insert(block.id, returned);
        }
    }
    result
}

fn try_sink(
    block: &SemanticBlock,
    returned: &IndexMap<i32, ReturnedLocal>,
) -> Option<SemanticBlock> {
    if block.statements.len() < 2 {
        return None;
    }
    let SemanticStatementKind::Branch { target_block } =
        &block.statements[block.statements.len() - 1].kind
    else {
        return None;
    };
    let local = returned.get(target_block)?;
    let assign_stmt = &block.statements[block.statements.len() - 2];
    let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    if *id != local.id {
        return None;
    }
    if let Some(cast) = &local.cast
        && !literal_like(value)
        && !(is_scalar(&value.ty) && is_scalar(&cast.ty))
        && !(matches!(value.ty, TypeConstraint::ManagedReference { .. })
            && matches!(cast.ty, TypeConstraint::ManagedReference { .. }))
    {
        return None;
    }
    // 汇合局部的类型就是那次赋值的意思：引用类型局部上的 0 是 null，写成 null 字面量。
    let mut value_arc = value.clone();
    if matches!(value.kind, SemanticExpressionKind::Constant { .. })
        && matches!(
            value.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        )
        && matches!(target.ty, TypeConstraint::ManagedReference { .. })
        && SemanticConstants::try_int64(value) == Some(0)
    {
        value_arc = Arc::new(SemanticExpression::constant(
            ConstValue::Null,
            target.ty.clone(),
            value.evidence.clone(),
        ));
    }
    let branch_stmt = &block.statements[block.statements.len() - 1];
    let mut statements: Vec<SemanticStatement> =
        block.statements[..block.statements.len() - 2].to_vec();
    statements.push(SemanticStatement {
        kind: SemanticStatementKind::Return {
            value: Some(local.wrap(value_arc)),
        },
        evidence: assign_stmt.evidence.union(&branch_stmt.evidence),
    });
    Some(SemanticBlock::with_exception_successors(
        block.id,
        statements,
        block.exception_successors.clone(),
    ))
}

fn literal_like(value: &SemanticExpression) -> bool {
    matches!(value.kind, SemanticExpressionKind::Constant { .. })
        || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if (name.as_ref() == "Default" && arguments.is_empty())
                || ((*name == Arc::from("ssa.select") || *name == Arc::from("cselect"))
                    && arguments.len() == 3
                    && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
                    && matches!(arguments[2].kind, SemanticExpressionKind::Constant { .. })))
}

fn is_scalar(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
    )
}

fn return_only_blocks(method: &SemanticMethod) -> IndexSet<i32> {
    let mut result = IndexSet::new();
    for block in &method.blocks {
        if block.statements.len() == 1
            && matches!(
                block.statements[0].kind,
                SemanticStatementKind::Return { .. }
            )
        {
            result.insert(block.id);
        }
    }
    result
}

fn collect_unread_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned: IndexSet<i32> = IndexSet::new();
    let mut read: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
                for expr in SemanticExpressionWalk::all(Some(value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        read.insert(*id);
                    }
                }
                continue;
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                    read.insert(*id);
                }
            }
        }
    }
    assigned.retain(|id| !read.contains(id));
    assigned
}

/// `tmp = new T(...); goto join; return other`：`tmp` 从未读过且是值类型构造，沉成 `return new T(...)`。
fn try_sink_unused_constructed_value(
    block: &SemanticBlock,
    return_type: &TypeConstraint,
    return_blocks: &IndexSet<i32>,
    returned_locals: &IndexMap<i32, ReturnedLocal>,
    unread: &IndexSet<i32>,
) -> Option<SemanticBlock> {
    if block.statements.len() < 2 {
        return None;
    }
    let SemanticStatementKind::Branch { target_block } =
        &block.statements[block.statements.len() - 1].kind
    else {
        return None;
    };
    if !return_blocks.contains(target_block) {
        return None;
    }
    let assign_stmt = &block.statements[block.statements.len() - 2];
    let SemanticStatementKind::Assign { target, value } = &assign_stmt.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    if !unread.contains(id)
        || !is_constructed_value(value)
        || !is_value_typed_construction(value, return_type)
    {
        return None;
    }
    if let Some(join_local) = returned_locals.get(target_block)
        && join_local.id == *id
    {
        return None;
    }
    let branch_stmt = &block.statements[block.statements.len() - 1];
    let mut statements: Vec<SemanticStatement> =
        block.statements[..block.statements.len() - 2].to_vec();
    statements.push(SemanticStatement {
        kind: SemanticStatementKind::Return {
            value: Some(value.clone()),
        },
        evidence: assign_stmt.evidence.union(&branch_stmt.evidence),
    });
    Some(SemanticBlock::with_exception_successors(
        block.id,
        statements,
        block.exception_successors.clone(),
    ))
}

fn is_constructed_value(value: &SemanticExpression) -> bool {
    matches!(value.kind, SemanticExpressionKind::NewObject { .. })
        || matches!(&value.kind, SemanticExpressionKind::Call { method: Some(m), display_name, .. }
            if matches!(m.name.as_ref(), ".ctor" | "ctor")
                || matches!(display_name.as_ref(), ".ctor" | "ctor"))
}

fn is_value_typed_construction(value: &SemanticExpression, return_type: &TypeConstraint) -> bool {
    let TypeConstraint::ManagedValue {
        ty: returned_type, ..
    } = return_type
    else {
        return false;
    };
    if returned_type.name.as_ref() == "Void" {
        return false;
    }
    match &value.ty {
        TypeConstraint::ManagedValue { ty: value_type, .. } => {
            TypeKey::same_definition(value_type, returned_type)
        }
        _ => match &value.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => {
                TypeKey::same_definition(object_type, returned_type)
            }
            _ => false,
        },
    }
}

#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}
