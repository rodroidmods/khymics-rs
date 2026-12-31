//! Port of `Khymics.Decompiler/Semantics/UnassignedEnclosingThisFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct UnassignedEnclosingThisFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把「从未赋值、却拿来读宿主实例字段」的局部收成 `this`。
pub struct UnassignedEnclosingThisFolding;

impl UnassignedEnclosingThisFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> UnassignedEnclosingThisFoldingResult {
    if method.is_static {
        return UnassignedEnclosingThisFoldingResult { method, folded: 0 };
    }
    let self_param = this_parameter(&method);
    let assigned = assigned_locals(&method);
    let candidates = candidate_locals(&method, &assigned, lookup);
    let rewrite_hoisted_this =
        !DisplayClassLambdaFolding::is_state_machine_name(Some(&method.method.declaring_type.name))
            && !DisplayClassLambdaFolding::is_display_class_name(Some(
                &method.method.declaring_type.name,
            ));
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            let next = rewrite_statement(
                statement,
                &self_param,
                &candidates,
                rewrite_hoisted_this,
                &mut folded,
            );
            changed |= !std::ptr::eq(&next, statement);
            statements.push(next);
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
    if folded == 0 {
        UnassignedEnclosingThisFoldingResult { method, folded: 0 }
    } else {
        UnassignedEnclosingThisFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

fn candidate_locals(
    method: &SemanticMethod,
    assigned: &IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> IndexSet<i32> {
    let enclosing = method.method.declaring_type.clone();
    let mut candidates: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            consider_store(statement, &enclosing, assigned, &mut candidates, lookup);
            for root in roots_of(statement) {
                collect(&root, &enclosing, assigned, &mut candidates, lookup);
            }
        }
    }
    let enclosing_clone = enclosing.clone();
    candidates.retain(|id| !used_as_foreign_instance(method, *id, &enclosing_clone));
    // 栈指针永远不是 this。
    let sp_locals = stack_pointer_locals(method);
    candidates.retain(|id| !sp_locals.contains(id));
    // 返回缓冲（整颗读出来返回的局部）永远不是 this。
    for id in returned_whole_locals(method) {
        candidates.shift_remove(&id);
    }
    candidates
}

fn returned_whole_locals(method: &SemanticMethod) -> IndexSet<i32> {
    if !matches!(method.return_type, TypeConstraint::ManagedValue { .. }) {
        return IndexSet::new();
    }
    let mut result = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
                match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        result.insert(*id);
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.compound" | "load.unknown")
                        && matches!(
                            arguments.first().map(|a| &a.kind),
                            Some(SemanticExpressionKind::Local { id: _, .. })
                        ) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                            result.insert(*id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    result
}

fn stack_pointer_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut result = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local {
                    id,
                    preferred_name: Some(name),
                    ..
                } = &node.kind
                    && matches!(
                        name.to_ascii_lowercase().as_str(),
                        "sp" | "wsp" | "fp" | "x29"
                    )
                {
                    result.insert(*id);
                }
            }
        }
    }
    result
}

/// 从未赋值的局部若是别的类型的实例指针，不能收成宿主 this。
fn used_as_foreign_instance(method: &SemanticMethod, local_id: i32, enclosing: &TypeKey) -> bool {
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        method: Some(m),
                        ..
                    } if mentions_local(receiver, local_id)
                        && !same_type(&m.declaring_type, enclosing) =>
                    {
                        return true;
                    }
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        key,
                        is_static: false,
                    } if mentions_local(receiver, local_id)
                        && !same_type(&key.declaring_type, enclosing) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn mentions_local(expression: &SemanticExpression, local_id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id == local_id,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
            if SemanticConstants::try_int64(right).is_some() {
                mentions_local(left, local_id)
            } else if matches!(operator.as_ref(), "+" | "add")
                && SemanticConstants::try_int64(left).is_some()
            {
                mentions_local(right, local_id)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn collect(
    expression: &SemanticExpression,
    enclosing: &TypeKey,
    assigned: &IndexSet<i32>,
    candidates: &mut IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) {
    consider_address(expression, enclosing, assigned, candidates, lookup);
    match &expression.kind {
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if !assigned.contains(id))
            && same_type(&key.declaring_type, enclosing) =>
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                candidates.insert(*id);
            }
            collect(receiver, enclosing, assigned, candidates, lookup);
        }
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(m),
            arguments,
            ..
        } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if !assigned.contains(id))
            && same_type(&m.declaring_type, enclosing) =>
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                candidates.insert(*id);
            }
            collect(receiver, enclosing, assigned, candidates, lookup);
            for argument in arguments.iter() {
                collect(argument, enclosing, assigned, candidates, lookup);
            }
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            if let Some(receiver) = receiver {
                collect(receiver, enclosing, assigned, candidates, lookup);
            }
            for argument in arguments.iter() {
                collect(argument, enclosing, assigned, candidates, lookup);
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(receiver) = receiver {
                collect(receiver, enclosing, assigned, candidates, lookup);
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                collect(argument, enclosing, assigned, candidates, lookup);
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            for argument in arguments.iter() {
                collect(argument, enclosing, assigned, candidates, lookup);
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            collect(left, enclosing, assigned, candidates, lookup);
            collect(right, enclosing, assigned, candidates, lookup);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            collect(operand, enclosing, assigned, candidates, lookup);
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            collect(array, enclosing, assigned, candidates, lookup);
            collect(index, enclosing, assigned, candidates, lookup);
            if let Some(trailing) = second {
                collect(trailing, enclosing, assigned, candidates, lookup);
            }
        }
        _ => {}
    }
}

fn consider_address(
    expression: &SemanticExpression,
    enclosing: &TypeKey,
    assigned: &IndexSet<i32>,
    candidates: &mut IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) {
    let Some(lookup) = lookup else {
        return;
    };
    let Some((owner, offset)) = try_owner_offset(expression) else {
        return;
    };
    consider_owner(&owner, offset, enclosing, assigned, candidates, lookup);
}

fn consider_store(
    statement: &SemanticStatement,
    enclosing: &TypeKey,
    assigned: &IndexSet<i32>,
    candidates: &mut IndexSet<i32>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) {
    let Some(lookup) = lookup else {
        return;
    };
    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
        return;
    };
    if arguments.len() < 3 {
        return;
    }
    let Some(offset) = SemanticConstants::try_int64(arguments.last().expect("last")) else {
        return;
    };
    let owner = Arc::new(arguments[arguments.len() - 2].clone());
    consider_owner(&owner, offset, enclosing, assigned, candidates, lookup);
}

fn consider_owner(
    owner: &Arc<SemanticExpression>,
    offset: i64,
    enclosing: &TypeKey,
    assigned: &IndexSet<i32>,
    candidates: &mut IndexSet<i32>,
    lookup: &dyn IInstanceFieldLookup,
) {
    if let SemanticExpressionKind::Local { id, .. } = &owner.kind
        && !assigned.contains(id)
        && !is_foreign_typed(owner, enclosing)
        && lookup
            .find_instance_field(enclosing, offset, Some(enclosing))
            .is_some()
    {
        candidates.insert(*id);
    }
}

/// sret 缓冲经常被标成返回值类型，位移却和宿主字段撞号——那不是 this。
fn is_foreign_typed(local: &SemanticExpression, enclosing: &TypeKey) -> bool {
    let key = match &local.ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(ty), .. } if !ty.name.is_empty() => {
            Some(ty.clone())
        }
        _ => None,
    };
    key.is_some_and(|typed| !TypeKey::same_definition(&typed, enclosing))
}

fn try_owner_offset(expression: &SemanticExpression) -> Option<(Arc<SemanticExpression>, i64)> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") => {
            if let Some(offset) = SemanticConstants::try_int64(right) {
                Some((left.clone(), offset))
            } else if let Some(offset) = SemanticConstants::try_int64(left) {
                Some((right.clone(), offset))
            } else {
                None
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add" | "arm64.add" | "arm64.store_writeback" | "arm64.address_writeback"
        ) && arguments.len() >= 2 =>
        {
            SemanticConstants::try_int64(&arguments[1])
                .map(|offset| (Arc::new(arguments[0].clone()), offset))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
            SemanticConstants::try_int64(&arguments[0])
                .map(|offset| (Arc::new(arguments[1].clone()), offset))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() >= 2 => {
            SemanticConstants::try_int64(&arguments[1])
                .map(|offset| (Arc::new(arguments[0].clone()), offset))
        }
        _ => None,
    }
}

fn rewrite_statement(
    statement: &SemanticStatement,
    self_param: &Arc<SemanticExpression>,
    candidates: &IndexSet<i32>,
    rewrite_hoisted_this: bool,
    folded: &mut i32,
) -> SemanticStatement {
    let kind = match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
            target: rewrite_expr(target, self_param, candidates, false, folded),
            value: rewrite_expr(value, self_param, candidates, rewrite_hoisted_this, folded),
        },
        SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
            value: rewrite_expr(value, self_param, candidates, rewrite_hoisted_this, folded),
        },
        SemanticStatementKind::Return { value } => SemanticStatementKind::Return {
            value: value
                .as_ref()
                .map(|v| rewrite_expr(v, self_param, candidates, rewrite_hoisted_this, folded)),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatementKind::Throw {
            value: rewrite_expr(value, self_param, candidates, rewrite_hoisted_this, folded),
            runtime_raised: *runtime_raised,
            is_rethrow: *is_rethrow,
        },
        SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } => SemanticStatementKind::ConditionalBranch {
            condition: rewrite_expr(
                condition,
                self_param,
                candidates,
                rewrite_hoisted_this,
                folded,
            ),
            true_block: *true_block,
            false_block: *false_block,
        },
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => SemanticStatementKind::StoreIntrinsic {
            name: name.clone(),
            arguments: Arc::from(
                arguments
                    .iter()
                    .map(|a| {
                        let rewritten = rewrite_expr(
                            &Arc::new(a.clone()),
                            self_param,
                            candidates,
                            rewrite_hoisted_this,
                            folded,
                        );
                        (*rewritten).clone()
                    })
                    .collect::<Vec<_>>(),
            ),
            access_width: *access_width,
            value_count: *value_count,
            zero_from: *zero_from,
        },
        _ => return statement.clone(),
    };
    SemanticStatement {
        kind,
        evidence: statement.evidence.clone(),
    }
}

fn rewrite_expr(
    expression: &Arc<SemanticExpression>,
    self_param: &Arc<SemanticExpression>,
    candidates: &IndexSet<i32>,
    rewrite_hoisted_this: bool,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && candidates.contains(id)
    {
        *folded += 1;
        return self_param.clone();
    }
    if rewrite_hoisted_this
        && let SemanticExpressionKind::Field { key, .. } = &expression.kind
        && key.name.contains("4__this")
    {
        *folded += 1;
        return self_param.clone();
    }
    match &expression.kind {
        SemanticExpressionKind::Call { .. } => rewrite_call(
            expression,
            self_param,
            candidates,
            rewrite_hoisted_this,
            folded,
        ),
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::Field { receiver: r, .. } = &mut expr.kind {
                *r = receiver.as_ref().map(|recv| {
                    rewrite_expr(recv, self_param, candidates, rewrite_hoisted_this, folded)
                });
            }
            let _ = (key, is_static);
            Arc::new(expr)
        }
        SemanticExpressionKind::NewObject { arguments: _, .. } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::NewObject {
                arguments: args, ..
            } = &mut expr.kind
            {
                *args = rewrite_list(args, self_param, candidates, rewrite_hoisted_this, folded);
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            type_parameters,
            structured_body,
        } => {
            let mut new_body: Vec<SemanticStatement> = body
                .iter()
                .map(|s| rewrite_statement(s, self_param, candidates, rewrite_hoisted_this, folded))
                .collect();
            if let Some(graph_method) = graph {
                let mut graph_clone = (**graph_method).clone();
                let mut rewritten_blocks = Vec::new();
                for block in &graph_clone.blocks {
                    let statements: Vec<SemanticStatement> = block
                        .statements
                        .iter()
                        .map(|s| {
                            rewrite_statement(
                                s,
                                self_param,
                                candidates,
                                rewrite_hoisted_this,
                                folded,
                            )
                        })
                        .collect();
                    rewritten_blocks.push(SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ));
                }
                graph_clone.blocks = rewritten_blocks;
                return Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: Arc::from(new_body.drain(..).collect::<Vec<_>>()),
                        graph: Some(Arc::new(graph_clone)),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ));
            }
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: Arc::from(new_body),
                    graph: None,
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
        }
        SemanticExpressionKind::RuntimeIntrinsic { .. } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut expr.kind
            {
                *args = rewrite_list(args, self_param, candidates, rewrite_hoisted_this, folded);
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Binary { .. } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::Binary { left, right, .. } = &mut expr.kind {
                *left = rewrite_expr(left, self_param, candidates, rewrite_hoisted_this, folded);
                *right = rewrite_expr(right, self_param, candidates, rewrite_hoisted_this, folded);
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::Unary { .. } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::Unary { operand, .. } = &mut expr.kind {
                *operand = rewrite_expr(
                    operand,
                    self_param,
                    candidates,
                    rewrite_hoisted_this,
                    folded,
                );
            }
            Arc::new(expr)
        }
        SemanticExpressionKind::ArrayElement { .. } => {
            let mut expr = SemanticExpression::clone(&*expression);
            if let SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } = &mut expr.kind
            {
                *array = rewrite_expr(array, self_param, candidates, rewrite_hoisted_this, folded);
                *index = rewrite_expr(index, self_param, candidates, rewrite_hoisted_this, folded);
                if let Some(second) = second {
                    *second =
                        rewrite_expr(second, self_param, candidates, rewrite_hoisted_this, folded);
                }
            }
            Arc::new(expr)
        }
        _ => expression.clone(),
    }
}

fn rewrite_list(
    expressions: &[SemanticExpression],
    self_param: &Arc<SemanticExpression>,
    candidates: &IndexSet<i32>,
    rewrite_hoisted_this: bool,
    folded: &mut i32,
) -> Arc<[SemanticExpression]> {
    Arc::from(
        expressions
            .iter()
            .map(|e| {
                let rewritten = rewrite_expr(
                    &Arc::new(e.clone()),
                    self_param,
                    candidates,
                    rewrite_hoisted_this,
                    folded,
                );
                (*rewritten).clone()
            })
            .collect::<Vec<_>>(),
    )
}

fn rewrite_call(
    call: &Arc<SemanticExpression>,
    self_param: &Arc<SemanticExpression>,
    candidates: &IndexSet<i32>,
    rewrite_hoisted_this: bool,
    folded: &mut i32,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        receiver,
        arguments,
        method,
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    let mut new_receiver = receiver
        .as_ref()
        .map(|r| rewrite_expr(r, self_param, candidates, rewrite_hoisted_this, folded));
    let new_arguments = rewrite_list(
        arguments,
        self_param,
        candidates,
        rewrite_hoisted_this,
        folded,
    );
    if let (Some(rec), Some(host), Some(key)) = (&new_receiver, host_type(self_param), method)
        && TypeKey::same_definition(&key.declaring_type, &host)
        && receiver_cannot_be_instance(rec, &host)
    {
        *folded += 1;
        new_receiver = Some(self_param.clone());
    }
    let mut expr = (**call).clone();
    if let SemanticExpressionKind::Call {
        receiver: r,
        arguments: a,
        ..
    } = &mut expr.kind
    {
        *r = new_receiver;
        *a = new_arguments;
    }
    Arc::new(expr)
}

fn host_type(self_param: &SemanticExpression) -> Option<TypeKey> {
    match &self_param.ty {
        TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

fn receiver_cannot_be_instance(receiver: &SemanticExpression, enclosing: &TypeKey) -> bool {
    if matches!(
        &receiver.kind,
        SemanticExpressionKind::Parameter { index: -1 | 0, .. }
    ) {
        return false;
    }
    match &receiver.ty {
        TypeConstraint::Integer { .. }
        | TypeConstraint::Float { .. }
        | TypeConstraint::Enum { .. } => true,
        TypeConstraint::ManagedValue { ty, .. } => !TypeKey::same_definition(ty, enclosing),
        _ => false,
    }
}

fn this_parameter(method: &SemanticMethod) -> Arc<SemanticExpression> {
    for parameter in method.parameters.iter() {
        if matches!(
            parameter.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) {
            return Arc::new(parameter.clone());
        }
    }
    Arc::new(SemanticExpression::parameter(
        -1,
        "this",
        TypeConstraint::ManagedReference {
            ty: Some(method.method.declaring_type.clone()),
            evidence: EvidenceSet::empty(),
        },
        EvidenceSet::empty(),
    ))
}

fn assigned_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
            }
        }
    }
    assigned
}

fn roots_of(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => vec![target.clone(), value.clone()],
        SemanticStatementKind::Expression { value } => vec![value.clone()],
        SemanticStatementKind::Return { value: Some(value) } => vec![value.clone()],
        SemanticStatementKind::Throw { value, .. } => vec![value.clone()],
        SemanticStatementKind::ConditionalBranch { condition, .. } => vec![condition.clone()],
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            arguments.iter().map(|a| Arc::new(a.clone())).collect()
        }
        _ => Vec::new(),
    }
}

fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
    CompilerGeneratedNames::same_type_name(&left.full_name(), &right.full_name())
        || CompilerGeneratedNames::same(&left.name, &right.name)
}
