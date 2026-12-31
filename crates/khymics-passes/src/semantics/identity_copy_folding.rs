//! Port of `Khymics.Decompiler/Semantics/IdentityCopyFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct IdentityCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把「局部 = 形参/另一个局部」这种纯拷贝收回去（整方法替换、拷贝链解析、源改名跟随）。
pub struct IdentityCopyFolding;

impl IdentityCopyFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> IdentityCopyFoldingResult {
    let (method, dropped) = drop_redundant_self_narrowings(method);
    let (copies, names) = collect_copies(&method);
    if copies.is_empty() {
        return IdentityCopyFoldingResult {
            method,
            folded: dropped,
        };
    }
    let renames = renamed(&copies, &names);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = dropped;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && copies.contains_key(id)
            {
                folded += 1;
                changed = true;
                continue;
            }
            let next = rewrite(statement, &copies, &renames);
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
    if folded == 0 && rewritten.is_empty() {
        IdentityCopyFoldingResult { method, folded: 0 }
    } else {
        IdentityCopyFoldingResult {
            method: if rewritten.is_empty() {
                method
            } else {
                SemanticReachability::keep_reachable(&method, &rewritten)
            },
            folded,
        }
    }
}

fn collect_copies(
    method: &SemanticMethod,
) -> (
    IndexMap<i32, Arc<SemanticExpression>>,
    IndexMap<i32, Option<Arc<str>>>,
) {
    let mut names: IndexMap<i32, Option<Arc<str>>> = IndexMap::new();
    let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    let mut destinations: IndexMap<i32, TypeConstraint> = IndexMap::new();
    let mut captured: IndexSet<i32> = IndexSet::new();
    let mut assigned_in_lambdas: IndexSet<i32> = IndexSet::new();
    let mut assigned_parameters: IndexSet<i32> = IndexSet::new();
    let mut mutation = Mutations::default();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            note_lambda_locals(
                statement,
                &mut captured,
                &mut assigned_in_lambdas,
                &mut assigned_parameters,
            );
            mutation.note(statement);
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
            {
                assigned_parameters.insert(*index);
            }
            // 调用把结果写进 sret 缓冲，帧变量恢复把缓冲换成了那颗局部：这次写也是它的一次定义。
            for call in SemanticExpressionWalk::all_statement(statement) {
                if let Some(written) = structure_return_local(&call) {
                    let id = match &written.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    if !assignments.contains_key(&id) {
                        assignments.insert(id, Vec::new());
                        destinations.insert(id, written.ty.clone());
                        names.insert(id, local_name(&written));
                    }
                    assignments.get_mut(&id).expect("entry").push(call.clone());
                }
            }
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !assignments.contains_key(id) {
                assignments.insert(*id, Vec::new());
                destinations.insert(*id, target.ty.clone());
                names.insert(*id, local_name(target));
            }
            assignments.get_mut(id).expect("entry").push(value.clone());
        }
    }

    let mut copies: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    let mut stability: Option<SemanticValueStability> = None;
    let mut definitions: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
    for (id, values) in &assignments {
        let first = &values[0];
        let first_is_assigned_param = matches!(&first.kind,
            SemanticExpressionKind::Parameter { index, .. } if assigned_parameters.contains(index));
        let captured_blocked = captured.contains(id)
            && !(matches!(&first.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
                || matches!(&first.kind, SemanticExpressionKind::Parameter { .. }
                    if matches!(first.ty, TypeConstraint::ManagedReference { .. })));
        if values.is_empty()
            || first_is_assigned_param
            || captured_blocked
            || !matches!(
                first.kind,
                SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
            )
            || matches!(&first.kind, SemanticExpressionKind::Local { id: self_id, .. } if *self_id == *id)
            || values.iter().any(|v| !same_identity(v, first))
            || is_narrowing_identity(&destinations[id], &first.ty)
        {
            continue;
        }
        if let SemanticExpressionKind::Local { id: source_id, .. } = &first.kind
            && (assignments.get(source_id).is_some_and(|v| v.len() > 1)
                || assigned_in_lambdas.contains(source_id))
        {
            continue;
        }
        if is_separate_storage(
            *id,
            first,
            &destinations,
            &mutation,
            &captured,
            method,
            &mut stability,
            &mut definitions,
        ) {
            continue;
        }
        if is_externally_aliased_by_ref(first)
            && !source_unchanged_at_every_use(
                method,
                *id,
                first,
                stability.get_or_insert_with(|| SemanticValueStability::new(method)),
            )
        {
            continue;
        }
        copies.insert(*id, first.clone());
    }

    // NOTE(port): `IL2CPP_TRACE_IDCOPY` trace printing needs SemanticDump
    // (foundation); the gate computation above is unchanged.

    // 拷贝链按落到的根再查一遍（首尾不成立的那颗拷贝留着）。
    loop {
        if copies.is_empty() {
            break;
        }
        let (resolved, cyclic) = resolve(&copies);
        if !cyclic.is_empty() {
            for id in &cyclic {
                copies.shift_remove(id);
            }
            continue;
        }
        let broken: Vec<i32> = resolved
            .iter()
            .filter_map(|(id, value)| {
                (!same_identity(value, &copies[id])
                    && is_separate_storage(
                        *id,
                        value,
                        &destinations,
                        &mutation,
                        &captured,
                        method,
                        &mut stability,
                        &mut definitions,
                    ))
                .then_some(*id)
            })
            .collect();
        if broken.is_empty() {
            return (resolved, names);
        }
        for id in broken {
            copies.shift_remove(&id);
        }
    }
    (copies, names)
}

fn local_name(expression: &SemanticExpression) -> Option<Arc<str>> {
    match &expression.kind {
        SemanticExpressionKind::Local { preferred_name, .. } => preferred_name.clone(),
        _ => None,
    }
}

fn is_separate_storage(
    id: i32,
    source: &Arc<SemanticExpression>,
    destinations: &IndexMap<i32, TypeConstraint>,
    mutation: &Mutations,
    captured: &IndexSet<i32>,
    method: &SemanticMethod,
    stability: &mut Option<SemanticValueStability>,
    definitions: &mut Option<IndexMap<i32, Arc<SemanticExpression>>>,
) -> bool {
    // 值类型的拷贝是另一块存储；被直接取地址/按 ref 传的拷贝同样独立。
    let is_value = matches!(
        destinations.get(&id),
        Some(TypeConstraint::ManagedValue { .. })
    ) || matches!(source.ty, TypeConstraint::ManagedValue { .. });
    let copy_mutated =
        mutation.direct_locals.contains(&id) || (is_value && mutation.locals.contains(&id));
    let source_mutated =
        mutation.is_directly_mutated(source) || (is_value && mutation.is_mutated(source));
    if !copy_mutated && !source_mutated {
        return false;
    }
    // 拷贝被就地改写且源是外部可见存储：绝不能合并。
    if copy_mutated && is_externally_visible_storage(source) {
        return true;
    }
    mutation.occurrences(source) != 1
        && (captured.contains(&id)
            || (copy_mutated
                && (source_mutated
                    || !source_is_dead_once_the_copy_is_written(
                        method,
                        id,
                        source,
                        is_value,
                        definitions.get_or_insert_with(|| SemanticDefinitions::collect(method)),
                    ))
                || (!copy_mutated
                    && !source_unchanged_at_every_use(
                        method,
                        id,
                        source,
                        stability.get_or_insert_with(|| SemanticValueStability::new(method)),
                    ))))
}

fn is_externally_visible_storage(source: &SemanticExpression) -> bool {
    matches!(&source.kind, SemanticExpressionKind::Parameter { index: -1, .. }
        if matches!(source.ty, TypeConstraint::ManagedValue { .. }))
        || is_externally_aliased_by_ref(&Arc::new(source.clone()))
}

fn is_externally_aliased_by_ref(source: &Arc<SemanticExpression>) -> bool {
    (matches!(&source.kind, SemanticExpressionKind::Parameter { .. }
        if ByRefParameterAccessFolding::is_by_ref(source)))
        || matches!(&source.kind, SemanticExpressionKind::Local { .. }
            if matches!(source.ty, TypeConstraint::ManagedByRef { .. }))
}

fn structure_return_local(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Call {
            structure_return: Some(local),
            ..
        }
        | SemanticExpressionKind::RuntimeIntrinsic {
            structure_return: Some(local),
            ..
        } if matches!(local.kind, SemanticExpressionKind::Local { .. }) => Some(local.clone()),
        _ => None,
    }
}

/// 拷贝的使用点上，源都还是到达这里的拷贝时的值。
fn source_unchanged_at_every_use(
    method: &SemanticMethod,
    copy: i32,
    source: &Arc<SemanticExpression>,
    stability: &SemanticValueStability,
) -> bool {
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let target_is_copy = matches!(&statement.kind,
                SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == copy));
            let mentions_copy = SemanticExpressionWalk::all_statement(statement).iter().any(
                |expr| {
                    matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == copy)
                        && !target_is_copy
                },
            );
            if mentions_copy
                && !stability.is_unchanged_since_assigned(
                    copy,
                    source,
                    block.id,
                    (index + 1) as i32,
                )
            {
                return false;
            }
        }
    }
    true
}

fn source_is_dead_once_the_copy_is_written(
    method: &SemanticMethod,
    copy: i32,
    source: &Arc<SemanticExpression>,
    is_value: bool,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut writes: Vec<(i32, usize)> = Vec::new();
    let mut reads: Vec<(i32, usize)> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expr| matches!(&expr.kind, SemanticExpressionKind::Lambda { .. }))
            {
                // 只有 lambda 体确实引用了 copy/source 时才放弃（见 LambdaTouches）。
                let touches = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .filter_map(|expr| match &expr.kind {
                        SemanticExpressionKind::Lambda { body, graph, .. } => {
                            Some((body.clone(), graph.clone()))
                        }
                        _ => None,
                    })
                    .any(|(body, graph)| lambda_touches(&body, graph.as_deref(), copy, source));
                if touches {
                    return false;
                }
            }
            let mut noted = Mutations::default();
            noted.note(statement);
            if noted.direct_locals.contains(&copy) || (is_value && noted.locals.contains(&copy)) {
                if is_value && carries_source_value(statement, copy, source, definitions) {
                    return false;
                }
                writes.push((block.id, index));
            }
            let is_the_copy_itself = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == copy)
                    && same_identity(value, source));
            if !is_the_copy_itself && noted.occurrences(source) > 0 {
                reads.push((block.id, index));
            }
        }
    }
    let mut reachable: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<i32> = writes
        .iter()
        .flat_map(|(bid, _)| SemanticReachability::successors(&blocks[bid]))
        .collect();
    while let Some(id) = pending.pop() {
        if reachable.insert(id)
            && let Some(next) = blocks.get(&id)
        {
            pending.extend(SemanticReachability::successors(next));
        }
    }
    !reads.iter().any(|(bid, index)| {
        reachable.contains(bid) || writes.iter().any(|(wb, wi)| wb == bid && index > wi)
    })
}

fn lambda_touches(
    body: &[SemanticStatement],
    graph: Option<&SemanticMethod>,
    copy: i32,
    source: &Arc<SemanticExpression>,
) -> bool {
    let mut statements: Vec<&SemanticStatement> = body.iter().collect();
    if let Some(graph) = graph {
        for block in graph.blocks.iter() {
            statements.extend(block.statements.iter());
        }
    }
    for statement in &statements {
        for expr in SemanticExpressionWalk::evaluated_statement(statement) {
            match &expr.kind {
                SemanticExpressionKind::Lambda {
                    body: nested_body,
                    graph: nested_graph,
                    parameters: _,
                    ..
                } => {
                    if lambda_touches(nested_body, nested_graph.as_deref(), copy, source) {
                        return true;
                    }
                }
                SemanticExpressionKind::Local { id, .. }
                    if *id == copy
                        || matches!(&source.kind, SemanticExpressionKind::Local { id: src, .. } if src == id) =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    // 形参源被 lambda 按外层编号引用也算（C# LambdaTouches 的参数支）：
    // evaluated_statement 不进入 lambda 体内的嵌套 lambda 参数绑定，这里以
    // 直接节点扫描补充形参命中。
    if let SemanticExpressionKind::Parameter {
        index: src_index,
        name: src_name,
        ..
    } = &source.kind
    {
        for statement in &statements {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Parameter { index, name, .. } = &expr.kind
                    && index == src_index
                    && name == src_name
                {
                    return true;
                }
            }
        }
    }
    false
}

fn carries_source_value(
    statement: &SemanticStatement,
    copy: i32,
    source: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let (written, into): (Option<Arc<SemanticExpression>>, Option<TypeKey>) = match &statement.kind
    {
        SemanticStatementKind::Assign { target, value } => match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == copy) => {
                (Some(value.clone()), Some(key.declaring_type.clone()))
            }
            SemanticExpressionKind::Field { .. } => (Some(value.clone()), None),
            _ => (None, None),
        },
        SemanticStatementKind::StoreIntrinsic { arguments, .. } if !arguments.is_empty() => {
            (Some(Arc::new(arguments[0].clone())), None)
        }
        _ => (None, None),
    };
    match written {
        Some(written) => {
            let mut seen: IndexSet<i32> = IndexSet::from([copy]);
            is_piece_of(
                &written,
                source,
                into.as_ref(),
                definitions,
                &mut seen,
                false,
            )
        }
        None => false,
    }
}

fn is_piece_of(
    value: &SemanticExpression,
    source: &Arc<SemanticExpression>,
    into: Option<&TypeKey>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    seen: &mut IndexSet<i32>,
    carried: bool,
) -> bool {
    if same_identity(&Arc::new(value.clone()), source) {
        return carried;
    }
    match &value.kind {
        SemanticExpressionKind::Local { id, .. } => {
            seen.insert(*id)
                && definitions.get(id).is_some_and(|defined| {
                    is_piece_of(defined, source, into, definitions, seen, true)
                })
        }
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } => {
            (into.is_none()
                || into == Some(&key.declaring_type)
                || !same_identity(receiver, source))
                && is_piece_of(receiver, source, into, definitions, seen, carried)
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if matches!(
            operator.as_ref(),
            "sign_extend"
                | "zero_extend"
                | "truncate"
                | "cast"
                | "int_convert"
                | "uint_convert"
                | "copy"
        ) =>
        {
            is_piece_of(operand, source, into, definitions, seen, carried)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if matches!(operator.as_ref(), ">>" | ">>u" | "&")
            && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
        {
            is_piece_of(left, source, into, definitions, seen, carried)
        }
        _ => false,
    }
}

/// 就地改写过的局部/形参，以及各自在赋值目标之外出现的次数。
#[derive(Default)]
struct Mutations {
    locals: IndexSet<i32>,
    parameters: IndexSet<i32>,
    direct_locals: IndexSet<i32>,
    direct_parameters: IndexSet<i32>,
    local_occurrences: IndexMap<i32, i32>,
    parameter_occurrences: IndexMap<i32, i32>,
}

impl Mutations {
    fn is_mutated(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => self.locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => self.parameters.contains(index),
            _ => false,
        }
    }

    fn is_directly_mutated(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => self.direct_locals.contains(id),
            SemanticExpressionKind::Parameter { index, .. } => {
                self.direct_parameters.contains(index)
            }
            _ => false,
        }
    }

    fn occurrences(&self, expression: &SemanticExpression) -> i32 {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.local_occurrences.get(id).copied().unwrap_or(0)
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                self.parameter_occurrences.get(index).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn note(&mut self, statement: &SemanticStatement) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => {
                if let SemanticExpressionKind::Field { .. } = &target.kind {
                    self.mark(root_of(target));
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if arguments.len() >= 2 => {
                // store.unknown(v, base, off) 基址在 [1]；双值 stp store.compound(v1, v2, base, off) 基址在 [2]。
                self.mark(root_of(&Arc::new(arguments[1].clone())));
                if name.as_ref() == "store.compound" && arguments.len() >= 3 {
                    self.mark(root_of(&Arc::new(arguments[2].clone())));
                }
            }
            _ => {}
        }
        for expr in SemanticExpressionWalk::all_statement(statement) {
            match &expr.kind {
                SemanticExpressionKind::Call {
                    structure_return: Some(sret),
                    ..
                } if matches!(
                    sret.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) =>
                {
                    self.mark_direct(Some(sret.clone()));
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    structure_return: Some(sret),
                    ..
                } if matches!(
                    sret.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) =>
                {
                    self.mark_direct(Some(sret.clone()));
                }
                SemanticExpressionKind::AddressOf { target }
                    if matches!(
                        target.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                {
                    self.mark_direct(Some(target.clone()));
                    self.mark(root_of(target));
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                {
                    if matches!(
                        operand.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        self.mark_direct(Some(operand.clone()));
                    }
                    self.mark(root_of(operand));
                }
                _ => {}
            }
            // 按引用实参、值类型接收者调用（与 C# Mutations.Note 的 Call/NewObject 支对应）。
            match &expr.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor,
                    receiver,
                    method,
                    display_name,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if matches!(
                            parameter_types.get(index),
                            Some(TypeConstraint::ManagedByRef { .. })
                        ) {
                            if matches!(
                                argument.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) {
                                self.mark_direct(Some(Arc::new(argument.clone())));
                            }
                            self.mark(root_of(&Arc::new(argument.clone())));
                        }
                    }
                    if *inlined_accessor != InlinedAccessorKind::Getter
                        && receiver
                            .as_ref()
                            .is_some_and(|r| matches!(r.ty, TypeConstraint::ManagedValue { .. }))
                    {
                        let name = method
                            .as_ref()
                            .map(|m| m.name.as_ref())
                            .unwrap_or(display_name.as_ref());
                        let is_standalone = matches!(&statement.kind, SemanticStatementKind::Expression { value } if std::ptr::eq(value.as_ref(), expr.as_ref()));
                        let read_only_query = name.starts_with("get_")
                            || matches!(
                                name,
                                "GetValueOrDefault"
                                    | "Equals"
                                    | "GetHashCode"
                                    | "ToString"
                                    | "CompareTo"
                                    | "GetType"
                                    | "GetTypeCode"
                            );
                        if is_standalone || !read_only_query {
                            self.mark(root_of(receiver.as_ref().expect("receiver")));
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if matches!(
                            parameter_types.get(index),
                            Some(TypeConstraint::ManagedByRef { .. })
                        ) {
                            if matches!(
                                argument.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) {
                                self.mark_direct(Some(Arc::new(argument.clone())));
                            }
                            self.mark(root_of(&Arc::new(argument.clone())));
                        }
                    }
                }
                _ => {}
            }
        }
        let target_arc: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
            _ => None,
        };
        for expr in SemanticExpressionWalk::all_statement(statement) {
            if target_arc
                .as_ref()
                .is_some_and(|t| std::ptr::eq(t.as_ref(), expr.as_ref()))
            {
                continue;
            }
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *self.local_occurrences.entry(*id).or_insert(0) += 1;
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    *self.parameter_occurrences.entry(*index).or_insert(0) += 1;
                }
                _ => {}
            }
        }
    }

    fn mark_direct(&mut self, root: Option<Arc<SemanticExpression>>) {
        match root {
            Some(expr) => match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    self.direct_locals.insert(*id);
                    self.locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    self.direct_parameters.insert(*index);
                    self.parameters.insert(*index);
                }
                _ => {}
            },
            None => {}
        }
    }

    fn mark(&mut self, root: Option<Arc<SemanticExpression>>) {
        match root {
            Some(expr) => match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    self.locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    self.parameters.insert(*index);
                }
                _ => {}
            },
            None => {}
        }
    }
}

fn root_of(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &current.kind
    {
        current = receiver.clone();
    }
    Some(current)
}

/// 源是只有寄存器名的局部、且收掉的拷贝目标里恰有一个源码名时，源改叫那个名字。
fn renamed(
    copies: &IndexMap<i32, Arc<SemanticExpression>>,
    names: &IndexMap<i32, Option<Arc<str>>>,
) -> IndexMap<i32, Arc<str>> {
    let mut by_source: IndexMap<i32, Vec<Arc<str>>> = IndexMap::new();
    for (id, source) in copies {
        if let SemanticExpressionKind::Local {
            id: source_id,
            preferred_name,
            ..
        } = &source.kind
            && is_register_name(preferred_name.as_deref())
            && !is_register_name(names.get(id).and_then(|n| n.as_deref()))
            && let Some(name) = names.get(id).and_then(|n| n.clone())
        {
            by_source.entry(*source_id).or_default().push(name);
        }
    }
    let mut result: IndexMap<i32, Arc<str>> = IndexMap::new();
    for (source, mut group_names) in by_source {
        group_names.sort();
        group_names.dedup();
        if group_names.len() == 1 {
            result.insert(source, group_names[0].clone());
        }
    }
    result
}

/// 降层按寄存器起的名（`x1`、`w8`、`v0`、`sp`），或者没有名字：不是源码里的名字。
pub fn is_register_name(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(name) => {
            name.is_empty()
                || matches!(name, "sp" | "wsp" | "fp" | "lr" | "xzr" | "wzr")
                || (name.len() >= 2
                    && matches!(
                        name.chars().next(),
                        Some('x' | 'w' | 'v' | 'd' | 's' | 'q' | 'h' | 'b')
                    )
                    && name[1..].chars().all(|c| c.is_ascii_digit()))
        }
    }
}

/// 寄存器名，或降层/结构化自己起的占位名：不是源码里的名字。
pub fn is_placeholder_name(name: Option<&str>) -> bool {
    match name {
        None => true,
        Some(name) => {
            is_register_name(Some(name))
                || name.starts_with("phi_tmp_")
                || name.starts_with("load_result")
                || name.starts_with("stack:")
                || name.starts_with("__switch_")
        }
    }
}

fn note_lambda_locals(
    statement: &SemanticStatement,
    captured: &mut IndexSet<i32>,
    assigned: &mut IndexSet<i32>,
    assigned_parameters: &mut IndexSet<i32>,
) {
    for lambda in SemanticExpressionWalk::all_statement(statement) {
        let SemanticExpressionKind::Lambda { body, graph, .. } = &lambda.kind else {
            continue;
        };
        let mut inners: Vec<&SemanticStatement> = body.iter().collect();
        if let Some(graph) = graph {
            for block in graph.blocks.iter() {
                inners.extend(block.statements.iter());
            }
        }
        for inner in inners {
            if let SemanticStatementKind::Assign { target, .. } = &inner.kind {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        assigned.insert(*id);
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        assigned_parameters.insert(*index);
                    }
                    _ => {}
                }
            }
            for local in SemanticExpressionWalk::all_statement(inner) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    captured.insert(*id);
                }
            }
        }
    }
}

fn is_narrowing_identity(destination: &TypeConstraint, source: &TypeConstraint) -> bool {
    let dest = type_key_of(destination);
    let src = type_key_of(source);
    matches!((dest, src), (Some(left), Some(right))
        if !TypeKey::same_definition(&left, &right) && is_system_object(&right) && !is_system_object(&left))
}

fn is_system_object(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object"
}

fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. }
        | TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn same_identity(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn resolve(
    copies: &IndexMap<i32, Arc<SemanticExpression>>,
) -> (IndexMap<i32, Arc<SemanticExpression>>, IndexSet<i32>) {
    let mut resolved: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    let mut cyclic: IndexSet<i32> = IndexSet::new();
    for id in copies.keys() {
        let mut current = copies[id].clone();
        let mut path: Vec<i32> = vec![*id];
        let mut seen: IndexSet<i32> = IndexSet::from([*id]);
        while let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind {
            let Some(next) = copies.get(local_id) else {
                break;
            };
            if !seen.insert(*local_id) {
                if let Some(start) = path.iter().position(|p| p == local_id) {
                    for index in start..path.len() {
                        cyclic.insert(path[index]);
                    }
                }
                break;
            }
            path.push(*local_id);
            current = next.clone();
        }
        resolved.insert(*id, current);
    }
    (resolved, cyclic)
}

fn rewrite(
    statement: &SemanticStatement,
    copies: &IndexMap<i32, Arc<SemanticExpression>>,
    renames: &IndexMap<i32, Arc<str>>,
) -> SemanticStatement {
    let touched = SemanticExpressionWalk::all_statement(statement).iter().any(|expr| {
        matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if copies.contains_key(id) || renames.contains_key(id))
    });
    if !touched {
        return statement.clone();
    }
    SemanticExpressionMap::map_statement(statement, &|expression: Arc<SemanticExpression>| {
        let replaced = match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if copies.contains_key(id) => {
                copies[id].clone()
            }
            _ => expression,
        };
        renamed_expr(replaced, renames)
    })
}

fn renamed_expr(
    expression: Arc<SemanticExpression>,
    renames: &IndexMap<i32, Arc<str>>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local {
        id,
        preferred_name: _,
        ssa_identity,
    } = &expression.kind
        && let Some(name) = renames.get(id)
    {
        return Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: *id,
                preferred_name: Some(name.clone()),
                ssa_identity: *ssa_identity,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        });
    }
    expression
}

// ===== 冗余自窄化消除（Demanded-Bits Congruence） =====

fn drop_redundant_self_narrowings(method: SemanticMethod) -> (SemanticMethod, i32) {
    let mut self_mask: IndexMap<i32, u64> = IndexMap::new();
    let mut self_defs: IndexSet<(i32, usize)> = IndexSet::new();
    let mut has_non_self_def: IndexSet<i32> = IndexSet::new();
    let mut disqualified: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            for lambda in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Lambda { body, graph, .. } = &lambda.kind {
                    let mut inners: Vec<&SemanticStatement> = body.iter().collect();
                    if let Some(graph) = graph {
                        for b in graph.blocks.iter() {
                            inners.extend(b.statements.iter());
                        }
                    }
                    for inner in inners {
                        for loc in SemanticExpressionWalk::all_statement(inner) {
                            if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                                disqualified.insert(*id);
                            }
                        }
                    }
                }
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let Some(sret) = structure_return_local(&expr) {
                    if let SemanticExpressionKind::Local { id, .. } = &sret.kind {
                        disqualified.insert(*id);
                    }
                } else if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
                    && matches!(operator.as_ref(), "&" | "ref" | "out" | "addr")
                    && matches!(operand.kind, SemanticExpressionKind::Local { .. })
                {
                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                        disqualified.insert(*id);
                    }
                } else if let SemanticExpressionKind::AddressOf { target } = &expr.kind {
                    for loc in SemanticExpressionWalk::all(Some(target)) {
                        if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                            disqualified.insert(*id);
                        }
                    }
                } else if let SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } = &expr.kind
                {
                    for (i, pty) in parameter_types.iter().enumerate() {
                        if matches!(pty, TypeConstraint::ManagedByRef { .. })
                            && matches!(
                                arguments.get(i).map(|a| &a.kind),
                                Some(SemanticExpressionKind::Local { id: _, .. })
                            )
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind {
                                disqualified.insert(*id);
                            }
                        }
                    }
                } else if let SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } = &expr.kind
                {
                    for (i, pty) in parameter_types.iter().enumerate() {
                        if matches!(pty, TypeConstraint::ManagedByRef { .. })
                            && matches!(
                                arguments.get(i).map(|a| &a.kind),
                                Some(SemanticExpressionKind::Local { id: _, .. })
                            )
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind {
                                disqualified.insert(*id);
                            }
                        }
                    }
                }
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if let Some(mask) = try_self_narrow_mask(value, *id) {
                        self_defs.insert((block.id, index));
                        let entry = self_mask.entry(*id).or_insert(mask);
                        *entry &= mask;
                    } else {
                        has_non_self_def.insert(*id);
                    }
                } else {
                    for loc in SemanticExpressionWalk::all(Some(target)) {
                        if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                            disqualified.insert(*id);
                        }
                    }
                }
            }
        }
    }
    let mut candidates: IndexMap<i32, u64> = self_mask
        .into_iter()
        .filter(|(id, mask)| {
            *mask != 0 && has_non_self_def.contains(id) && !disqualified.contains(id)
        })
        .collect();
    if candidates.is_empty() {
        return (method, 0);
    }
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            if candidates.is_empty() {
                return (method, 0);
            }
            if self_defs.contains(&(block.id, index))
                && matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)))
            {
                continue;
            }
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                        check_expr(target, u64::MAX, &mut candidates);
                    }
                    check_expr(value, u64::MAX, &mut candidates);
                }
                _ => {
                    for root in SemanticExpressionWalk::roots(statement) {
                        check_expr(&root, u64::MAX, &mut candidates);
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        return (method, 0);
    }
    let mut dropped = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut kept: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for (index, statement) in block.statements.iter().enumerate() {
            if self_defs.contains(&(block.id, index))
                && matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)))
            {
                dropped += 1;
                changed = true;
                continue;
            }
            kept.push(statement.clone());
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
    if rewritten.is_empty() {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            dropped,
        )
    }
}

fn check_expr(expression: &SemanticExpression, demanded: u64, candidates: &mut IndexMap<i32, u64>) {
    if candidates.is_empty() {
        return;
    }
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            if let Some(allowed) = candidates.get(id)
                && (demanded & !allowed) != 0
            {
                candidates.shift_remove(id);
            }
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if matches!(operator.as_ref(), "truncate" | "zero_extend") => match &expression.ty {
            TypeConstraint::Integer { width, .. } if *width >= 1 && *width <= 63 => {
                let width_mask = (1u64 << width) - 1;
                check_expr(operand, demanded & width_mask, candidates);
            }
            _ => check_expr(operand, demanded, candidates),
        },
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&" => {
            if let Some(right_mask) = SemanticConstants::try_int64(right) {
                check_expr(left, demanded & (right_mask as u64), candidates);
                check_expr(right, u64::MAX, candidates);
                return;
            }
            if let Some(left_mask) = SemanticConstants::try_int64(left) {
                check_expr(left, u64::MAX, candidates);
                check_expr(right, demanded & (left_mask as u64), candidates);
                return;
            }
            check_expr(left, u64::MAX, candidates);
            check_expr(right, u64::MAX, candidates);
        }
        _ => {
            for child in SemanticExpressionWalk::children(expression) {
                check_expr(&child, u64::MAX, candidates);
            }
        }
    }
}

fn try_self_narrow_mask(value: &SemanticExpression, local_id: i32) -> Option<u64> {
    match &value.kind {
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if operator.as_ref() == "truncate"
            && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) =>
        {
            match &value.ty {
                TypeConstraint::Integer { width, .. } if *width >= 1 && *width <= 32 => {
                    Some((1u64 << width) - 1)
                }
                _ => None,
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "&" => {
            if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && let Some(bits) = SemanticConstants::try_int64(right)
                && bits > 0
            {
                return Some(bits as u64);
            }
            if matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && let Some(bits) = SemanticConstants::try_int64(left)
                && bits > 0
            {
                return Some(bits as u64);
            }
            if let SemanticExpressionKind::Unary {
                operator: uop,
                operand,
                ..
            } = &left.kind
                && uop.as_ref() == "truncate"
                && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && let Some(bits) = SemanticConstants::try_int64(right)
                && bits > 0
            {
                let t_mask = match &left.ty {
                    TypeConstraint::Integer { width, .. } if *width >= 1 && *width <= 63 => {
                        (1u64 << width) - 1
                    }
                    _ => u64::MAX,
                };
                let mask = t_mask & (bits as u64);
                return (mask != 0).then_some(mask);
            }
            None
        }
        _ => None,
    }
}
