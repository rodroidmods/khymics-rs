//! Port of `Khymics.Decompiler/Structuring/StructuredSequentialTypeSplitPass.cs`
//! (1138 lines): 把同一寄存器槽上、类型互相冲突的顺序赋值拆成不同局部。
//! il2cpp 在 ARM 上复用 caller-saved：先装一个值类型，再装 `ToString()` 的
//! 字符串，SSA 仍是同一个 id，发射就会写成
//! `struct x = …; string y = (string)((object)x)`。只拆「本块直线上、后一次
//! 有效类型与前一次不兼容」的赋值；被环境变量引导的 `load.compound_part`
//! 向量视图走提升路径（`VectorRegisterView` + `ApplyPromotions`），不拆。
//!
//! NOTE(port): C# 的 `Counter` 里懒建的 `StructuredLiveness`（借用 `Original`
//! 树）在 Rust 无法自引用，改为 `CrossesLabels` 每次现算
//! `StructuredLiveness::new(original)`（只在存在外跳目标时）。`RewriteScope`
//! 末尾递归拆分嵌套 lambda 结构化体（C# `hasNestedLambda` 检查
//! `lambda.StructuredBody is not null`）按 C# 用
//! `StructuredExpressionMap::map` 实现。`IValueTypePartLookup` 面由本趟结构体槽位持有
//! （`with_lookups`），缺位时回落到 `context.value_type_parts`（C#
//! `context.FieldLookup as IValueTypePartLookup` 同面）：`None` 时 C# 的
//! `parts?.FindInstanceFieldByLayoutIndex(...)` 为空、提升里的
//! `load.compound_part` 不改写。`ReferenceEqualityComparer` 的集合/字典
//! （`Banned`、`wrappers`）落为值相等（`HashSet<SemanticStatement>` /
//! `Vec<(SemanticStatement, StructuredStatement)>`，同级 `goto_cleanup_pass.rs`
//! 惯例）——结构相等的原定义会被一并当作已禁止，语义上偏保守。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, StructuredExpressionMap, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_resolvers::IValueTypePartLookup;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `MaximumRounds`。
const MAXIMUM_ROUNDS: usize = 4;

/// owned 值（`&Arc<SemanticExpression>` → `SemanticExpression`）。
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

/// C# `Kind` 枚举（类型粗分类）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Other,
    Integer,
    Float,
    Pointer,
    ManagedReference,
    ManagedValue,
    Enum,
}

type PartsLookup = Arc<dyn IValueTypePartLookup + Send + Sync>;

/// C# `Counter`。
struct Counter {
    value: i32,
    /// 整个方法体里每个标签的 goto 次数。
    gotos: IndexMap<Arc<str>, i32>,
    /// 改写前的方法体：沿 goto 跳出改名段之后，落点按旧编号求活跃性。
    original: Option<StructuredStatement>,
    /// 上一轮核对出改名会漏出去的原定义，这轮不再拆。
    banned: HashSet<SemanticStatement>,
    /// lambda / 局部函数体里读到的局部（按引用捕获，不拆）。
    captured: HashSet<i32>,
    /// 这一轮拆出来的定义：改写后的语句、旧编号、原语句。
    splits: Vec<(SemanticStatement, i32, SemanticStatement)>,
    /// 正在改写的语句之后、同一块里所有有外来 goto 的落点处可能活着的局部。
    live_at_later_labels: Option<HashSet<i32>>,
    /// 正在改写的语句之后、同一块里跳到这段之外的 goto 目标。
    outgoing_targets: Option<HashSet<Arc<str>>>,
}

impl Counter {
    /// C# `CrossesLabels`。
    fn crosses_labels(&mut self, local: i32) -> bool {
        if self
            .live_at_later_labels
            .as_ref()
            .is_some_and(|live| live.contains(&local))
        {
            return true;
        }
        match (&self.outgoing_targets, &self.original) {
            (Some(targets), Some(original)) => {
                // NOTE(port): C# 懒建并缓存 liveness；Rust 现算（见文件头）。
                let liveness = StructuredLiveness::new(original);
                targets
                    .iter()
                    .any(|target| liveness.live_at_label(target, local))
            }
            _ => false,
        }
    }
}

/// C# `RewriteScope`。
fn rewrite_scope(
    body: &StructuredStatement,
    context: &StructuredResugaringContext,
    outer_captured: &HashSet<i32>,
    next_local_id: &mut i32,
    parts: Option<&PartsLookup>,
) -> StructuredStatement {
    let mut gotos: IndexMap<Arc<str>, i32> = IndexMap::new();
    StructuredLabels::count_gotos(body, &mut gotos);
    let mut banned: HashSet<SemanticStatement> = HashSet::new();
    // 仅当局部同时在当前作用域（lambda 外）与内层 lambda / 局部函数体内出现时，
    // 才是按引用捕获的外层变量，不可按顺序赋值拆开。严格只存在于 lambda 体内部的
    // 局部不是捕获变量，在下面递归处理 lambda 体时可以正常拆分。
    let mut outer_locals: HashSet<i32> = HashSet::new();
    collect_non_lambda_locals_stmt(body, &mut outer_locals);
    let mut lambda_locals: HashSet<i32> = HashSet::new();
    for lambda in StructuredExpressionWalk::all(body) {
        if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
            for found in SemanticExpressionWalk::all(Some(&lambda)) {
                if let Some(id) = local_id_of(&found) {
                    lambda_locals.insert(id);
                }
            }
        }
    }
    let mut captured: HashSet<i32> = outer_captured.clone();
    for id in &lambda_locals {
        if outer_locals.contains(id) {
            captured.insert(*id);
        }
    }

    let mut result = body.clone();
    for _ in 0..MAXIMUM_ROUNDS {
        let mut counter = Counter {
            value: *next_local_id,
            gotos: gotos.clone(),
            original: Some(body.clone()),
            banned: banned.clone(),
            captured: captured.clone(),
            splits: Vec::new(),
            live_at_later_labels: None,
            outgoing_targets: None,
        };
        let mut promotions: HashMap<i32, TypeConstraint> = HashMap::new();
        let rewritten = rewrite_block(
            body,
            &mut HashMap::new(),
            &mut HashMap::new(),
            &mut counter,
            &mut promotions,
            context,
        );
        let leaking = leaking_splits(&rewritten, &counter.splits);
        if leaking.is_empty() {
            *next_local_id = (*next_local_id).max(counter.value);
            result = apply_promotions(&rewritten, &promotions, parts);
            break;
        }
        banned.extend(leaking);
    }

    // 递归拆分嵌套 lambda 的结构化体（保持外层已捕获变量不被拆，允许 lambda 自己的局部槽按类型拆分）。
    let has_nested_lambda = StructuredExpressionWalk::all(&result)
        .iter()
        .any(|lambda| {
            matches!(
                &lambda.kind,
                SemanticExpressionKind::Lambda {
                    structured_body: Some(_),
                    ..
                }
            )
        });
    if has_nested_lambda {
        let shared_next = std::cell::Cell::new(*next_local_id);
        let mapped = StructuredExpressionMap::map(
            &result,
            &|node: Arc<SemanticExpression>| {
                if !matches!(
                    &node.kind,
                    SemanticExpressionKind::Lambda {
                        structured_body: Some(_),
                        ..
                    }
                ) {
                    return node;
                }
                let SemanticExpressionKind::Lambda {
                    structured_body: Some(nested_body),
                    ..
                } = &node.kind
                else {
                    unreachable!("checked above");
                };
                let mut next = shared_next.get();
                let rewritten = rewrite_scope(
                    nested_body.as_ref(),
                    context,
                    &captured,
                    &mut next,
                    parts,
                );
                shared_next.set(next);
                let mut updated = (*node).clone();
                if let SemanticExpressionKind::Lambda { structured_body, .. } = &mut updated.kind {
                    *structured_body = Some(Box::new(rewritten));
                }
                Arc::new(updated)
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        result = mapped;
        *next_local_id = shared_next.get();
    }

    result
}

/// C# `CollectNonLambdaLocals(StructuredStatement, …)`。
fn collect_non_lambda_locals_stmt(statement: &StructuredStatement, target: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            for root in SemanticExpressionWalk::roots(statement) {
                collect_non_lambda_locals_expr(&root, target);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_non_lambda_locals_stmt(item, target);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            collect_non_lambda_locals_expr(condition, target);
            collect_non_lambda_locals_stmt(then, target);
            if let Some(otherwise) = otherwise {
                collect_non_lambda_locals_stmt(otherwise, target);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            collect_non_lambda_locals_expr(condition, target);
            collect_non_lambda_locals_stmt(body, target);
        }
        StructuredStatement::DoWhile {
            body, condition, ..
        } => {
            collect_non_lambda_locals_stmt(body, target);
            collect_non_lambda_locals_expr(condition, target);
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => {
            for root in SemanticExpressionWalk::roots(initializer) {
                collect_non_lambda_locals_expr(&root, target);
            }
            collect_non_lambda_locals_expr(condition, target);
            for root in SemanticExpressionWalk::roots(iterator) {
                collect_non_lambda_locals_expr(&root, target);
            }
            collect_non_lambda_locals_stmt(body, target);
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            ..
        } => {
            if let Some(item_local) = item
                && let Some(id) = local_id_of(item_local)
            {
                target.insert(id);
            }
            collect_non_lambda_locals_expr(collection, target);
            collect_non_lambda_locals_stmt(body, target);
        }
        StructuredStatement::Using { resource, body, .. } => {
            if let Some(id) = local_id_of(resource) {
                target.insert(id);
            }
            collect_non_lambda_locals_stmt(body, target);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            collect_non_lambda_locals_expr(selector, target);
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect_non_lambda_locals_stmt(body, target);
                }
            }
            collect_non_lambda_locals_stmt(default, target);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            ..
        } => {
            if let Some(exception) = exception
                && let Some(id) = local_id_of(exception)
            {
                target.insert(id);
            }
            collect_non_lambda_locals_stmt(body, target);
            collect_non_lambda_locals_stmt(handler, target);
        }
        _ => {}
    }
}

/// C# `CollectNonLambdaLocals(SemanticExpression, …)`：不进入 lambda。
fn collect_non_lambda_locals_expr(expression: &SemanticExpression, target: &mut HashSet<i32>) {
    if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
        return;
    }
    if let Some(id) = local_id_of(expression) {
        target.insert(id);
        return;
    }
    for child in SemanticExpressionWalk::children(expression) {
        collect_non_lambda_locals_expr(&child, target);
    }
}

/// C# `LeakingSplits`。
fn leaking_splits(
    rewritten: &StructuredStatement,
    splits: &[(SemanticStatement, i32, SemanticStatement)],
) -> Vec<SemanticStatement> {
    let mut leaking: Vec<SemanticStatement> = Vec::new();
    if splits.is_empty() {
        return leaking;
    }
    // NOTE(port): C# 按引用相等建字典；Rust 按值相等查表（见文件头）。
    let mut wrappers: Vec<(SemanticStatement, StructuredStatement)> = Vec::new();
    collect_wrappers(rewritten, &mut wrappers);
    let liveness = StructuredLiveness::new(rewritten);
    for (statement, old, original) in splits {
        let wrapper = wrappers
            .iter()
            .find(|(candidate, _)| candidate == statement)
            .map(|(_, wrapper)| wrapper);
        match wrapper {
            None => leaking.push(original.clone()),
            Some(wrapper) => {
                if liveness.live_after(wrapper, *old) {
                    leaking.push(original.clone());
                }
            }
        }
    }
    leaking
}

/// C# `CollectWrappers`（Try 只收 Body/Handler、For 只收 Body 等，照原式）。
fn collect_wrappers(
    statement: &StructuredStatement,
    wrappers: &mut Vec<(SemanticStatement, StructuredStatement)>,
) {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            if !wrappers.iter().any(|(existing, _)| existing == semantic) {
                wrappers.push((semantic.clone(), statement.clone()));
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_wrappers(item, wrappers);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_wrappers(then, wrappers);
            if let Some(otherwise) = otherwise {
                collect_wrappers(otherwise, wrappers);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            collect_wrappers(body, wrappers);
        }
        StructuredStatement::For { body, .. } => {
            collect_wrappers(body, wrappers);
        }
        StructuredStatement::ForEach { body, .. } => {
            collect_wrappers(body, wrappers);
        }
        StructuredStatement::Using { body, .. } => {
            collect_wrappers(body, wrappers);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect_wrappers(body, wrappers);
                }
            }
            collect_wrappers(default, wrappers);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_wrappers(body, wrappers);
            collect_wrappers(handler, wrappers);
        }
        _ => {}
    }
}

/// C# `RewriteBlock`。
fn rewrite_block(
    block: &StructuredStatement,
    map: &mut HashMap<i32, i32>,
    last_type: &mut HashMap<i32, TypeConstraint>,
    counter: &mut Counter,
    promotions: &mut HashMap<i32, TypeConstraint>,
    context: &StructuredResugaringContext,
) -> StructuredStatement {
    let items = block_items(block);
    let labeled = !counter.gotos.is_empty();
    let live: Vec<Option<HashSet<i32>>> = if labeled {
        StructuredLabels::live_at_later_foreign_labels(block, &counter.gotos)
    } else {
        vec![None; items.len()]
    };
    let outgoing: Vec<Option<HashSet<Arc<str>>>> = if labeled {
        StructuredLabels::outgoing_targets_after(block)
    } else {
        vec![None; items.len()]
    };
    let saved_live = counter.live_at_later_labels.take();
    let saved_outgoing = counter.outgoing_targets.take();
    let mut statements: Vec<StructuredStatement> = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        counter.live_at_later_labels = live.get(index).cloned().flatten();
        counter.outgoing_targets = outgoing.get(index).cloned().flatten();
        statements.push(rewrite_statement(
            item, map, last_type, counter, promotions, context,
        ));
    }
    counter.live_at_later_labels = saved_live;
    counter.outgoing_targets = saved_outgoing;
    StructuredStatementFactory::block(statements)
}

fn cloned_maps(
    map: &HashMap<i32, i32>,
    last_type: &HashMap<i32, TypeConstraint>,
) -> (HashMap<i32, i32>, HashMap<i32, TypeConstraint>) {
    (map.clone(), last_type.clone())
}

/// C# `Rewrite(StructuredStatement, …)`。
fn rewrite_statement(
    statement: &StructuredStatement,
    map: &mut HashMap<i32, i32>,
    last_type: &mut HashMap<i32, TypeConstraint>,
    counter: &mut Counter,
    promotions: &mut HashMap<i32, TypeConstraint>,
    context: &StructuredResugaringContext,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Semantic {
            statement,
            evidence,
        } => StructuredStatement::Semantic {
            statement: rewrite_semantic(statement, map, last_type, counter, promotions, context),
            evidence: evidence.clone(),
        },
        StructuredStatement::Block { .. } => {
            let (mut nested_map, mut nested_last) = cloned_maps(map, last_type);
            rewrite_block(
                statement,
                &mut nested_map,
                &mut nested_last,
                counter,
                promotions,
                context,
            )
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let (mut then_map, mut then_last) = cloned_maps(map, last_type);
            let (mut else_map, mut else_last) = cloned_maps(map, last_type);
            StructuredStatement::If {
                condition: replace(condition, map),
                then: Box::new(rewrite_block(
                    then,
                    &mut then_map,
                    &mut then_last,
                    counter,
                    promotions,
                    context,
                )),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(rewrite_block(
                        otherwise,
                        &mut else_map,
                        &mut else_last,
                        counter,
                        promotions,
                        context,
                    ))
                }),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => {
            let (mut body_map, mut body_last) = cloned_maps(map, last_type);
            StructuredStatement::While {
                condition: replace(condition, map),
                body: Box::new(rewrite_block(
                    body,
                    &mut body_map,
                    &mut body_last,
                    counter,
                    promotions,
                    context,
                )),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => {
            let (mut body_map, mut body_last) = cloned_maps(map, last_type);
            StructuredStatement::DoWhile {
                body: Box::new(rewrite_block(
                    body,
                    &mut body_map,
                    &mut body_last,
                    counter,
                    promotions,
                    context,
                )),
                condition: replace(condition, map),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::For { .. } => {
            rewrite_for(statement, map, last_type, counter, promotions, context)
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => {
            let (mut body_map, mut body_last) = cloned_maps(map, last_type);
            StructuredStatement::ForEach {
                item: item.clone(),
                collection: replace(collection, map),
                body: Box::new(rewrite_block(
                    body,
                    &mut body_map,
                    &mut body_last,
                    counter,
                    promotions,
                    context,
                )),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => {
            let (mut body_map, mut body_last) = cloned_maps(map, last_type);
            StructuredStatement::Using {
                resource: resource.clone(),
                initializer: replace(initializer, map),
                body: Box::new(rewrite_block(
                    body,
                    &mut body_map,
                    &mut body_last,
                    counter,
                    promotions,
                    context,
                )),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            }
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => {
                        let (mut case_map, mut case_last) = cloned_maps(map, last_type);
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(rewrite_block(
                                body,
                                &mut case_map,
                                &mut case_last,
                                counter,
                                promotions,
                                context,
                            )),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    }
                    other => other.clone(),
                })
                .collect();
            let (mut default_map, mut default_last) = cloned_maps(map, last_type);
            StructuredStatement::Switch {
                selector: replace(selector, map),
                cases: Arc::from(new_cases),
                default: Box::new(rewrite_block(
                    default,
                    &mut default_map,
                    &mut default_last,
                    counter,
                    promotions,
                    context,
                )),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => {
            let (mut body_map, mut body_last) = cloned_maps(map, last_type);
            let (mut handler_map, mut handler_last) = cloned_maps(map, last_type);
            let new_catches: Arc<[CatchClause]> = if catches.is_empty() {
                catches.clone()
            } else {
                Arc::from(
                    catches
                        .iter()
                        .map(|clause| {
                            let (mut clause_map, mut clause_last) = cloned_maps(map, last_type);
                            CatchClause {
                                body: Box::new(rewrite_block(
                                    &clause.body,
                                    &mut clause_map,
                                    &mut clause_last,
                                    counter,
                                    promotions,
                                    context,
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|filter| replace(filter, map)),
                            }
                        })
                        .collect::<Vec<_>>(),
                )
            };
            let new_finally = finally.as_ref().map(|fin| {
                let (mut fin_map, mut fin_last) = cloned_maps(map, last_type);
                Box::new(rewrite_block(
                    fin,
                    &mut fin_map,
                    &mut fin_last,
                    counter,
                    promotions,
                    context,
                ))
            });
            StructuredStatement::Try {
                body: Box::new(rewrite_block(
                    body,
                    &mut body_map,
                    &mut body_last,
                    counter,
                    promotions,
                    context,
                )),
                handler: Box::new(rewrite_block(
                    handler,
                    &mut handler_map,
                    &mut handler_last,
                    counter,
                    promotions,
                    context,
                )),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: new_catches,
                finally: new_finally,
                is_fault: *is_fault,
            }
        }
        other => other.clone(),
    }
}

/// C# `RewriteFor`：初始化器在当前作用域内改写；体用克隆映射；迭代器回外层映射；
/// 附加初始化/迭代原样保留（照原式）。
fn rewrite_for(
    statement: &StructuredStatement,
    map: &mut HashMap<i32, i32>,
    last_type: &mut HashMap<i32, TypeConstraint>,
    counter: &mut Counter,
    promotions: &mut HashMap<i32, TypeConstraint>,
    context: &StructuredResugaringContext,
) -> StructuredStatement {
    let StructuredStatement::For {
        initializer,
        condition,
        iterator,
        body,
        evidence,
        extra_initializers,
        extra_iterators,
    } = statement
    else {
        return statement.clone();
    };
    let new_initializer =
        rewrite_semantic(initializer, map, last_type, counter, promotions, context);
    let new_condition = replace(condition, map);
    let (mut body_map, mut body_last) = cloned_maps(map, last_type);
    let new_body = rewrite_block(
        body,
        &mut body_map,
        &mut body_last,
        counter,
        promotions,
        context,
    );
    let new_iterator = rewrite_semantic(iterator, map, last_type, counter, promotions, context);
    StructuredStatement::For {
        initializer: new_initializer,
        condition: new_condition,
        iterator: new_iterator,
        body: Box::new(new_body),
        evidence: evidence.clone(),
        extra_initializers: extra_initializers.clone(),
        extra_iterators: extra_iterators.clone(),
    }
}

/// C# `Rewrite(SemanticStatement, …)`。
fn rewrite_semantic(
    statement: &SemanticStatement,
    map: &mut HashMap<i32, i32>,
    last_type: &mut HashMap<i32, TypeConstraint>,
    counter: &mut Counter,
    promotions: &mut HashMap<i32, TypeConstraint>,
    context: &StructuredResugaringContext,
) -> SemanticStatement {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let Some(local_id) = local_id_of(target)
    {
        let local_expr = owned(target);
        // 循环头的 `x = Uninitialized()` 只是给 φ 占位，类型往往还是寄存器宽度：
        // 记成上一次赋值会把随后的 string / 引用拆到另一个局部。
        let is_uninitialized = matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized"
        );
        if is_uninitialized {
            let kept = map.get(&local_id).copied().unwrap_or(local_id);
            let mut new_target = local_expr.clone();
            if let SemanticExpressionKind::Local { id, .. } = &mut new_target.kind {
                *id = kept;
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(new_target),
                    value: replace(value, map),
                },
                evidence: statement.evidence.clone(),
            };
        }

        let rewritten = replace(value, map);
        let mut effective = effective_type(&rewritten);
        let mut split = false;
        // 这次之前它在改写后的树里叫什么（外层可能已经拆过一次）。
        let previous_id = map.get(&local_id).copied().unwrap_or(local_id);
        if let Some(previous) = last_type.get(&local_id).cloned()
            && incompatible(&previous, &effective, Some(context))
        {
            // q/d 寄存器先被清成 0，循环里再装 Vector3 / Bounds 分量：同一颗值的
            // 回边，不是 struct 之后改放字符串。
            if let Some(vector_type) = vector_register_view(&previous, &effective) {
                promotions.insert(local_id, vector_type.clone());
                effective = vector_type;
            } else if !counter.crosses_labels(local_id)
                && !counter.banned.contains(statement)
                && !counter.captured.contains(&local_id)
            {
                let next_id = counter.value;
                counter.value += 1;
                map.insert(local_id, next_id);
                split = true;
            }
        }

        last_type.insert(local_id, effective.clone());
        let current_id = map.get(&local_id).copied().unwrap_or(local_id);
        // 没拆时保留原定型（查找循环的迭代器常是 i32，右值却是 Conflict 的 0）。
        let mut typed = local_expr.clone();
        if let SemanticExpressionKind::Local { id, .. } = &mut typed.kind {
            *id = current_id;
        }
        if split {
            typed.ty = effective.clone();
        }
        let result = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(typed),
                value: rewritten,
            },
            evidence: statement.evidence.clone(),
        };
        if split {
            counter
                .splits
                .push((result.clone(), previous_id, statement.clone()));
        }
        return result;
    }

    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: replace(target, map),
                value: replace(value, map),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: replace(value, map),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: value.as_ref().map(|value| replace(value, map)),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: replace(value, map),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

/// C# `Replace`（手动递归；Lambda 不进入，与 C# 一致）。
fn replace(
    expression: &Arc<SemanticExpression>,
    map: &HashMap<i32, i32>,
) -> Arc<SemanticExpression> {
    if let Some(id) = local_id_of(expression)
        && let Some(new_id) = map.get(&id)
        && *new_id != id
    {
        let mut updated = owned(expression);
        if let SemanticExpressionKind::Local { id: slot, .. } = &mut updated.kind {
            *slot = *new_id;
        }
        return Arc::new(updated);
    }
    // NewArray 走核心 MapOperands（C# `array.MapOperands`）。
    if matches!(expression.kind, SemanticExpressionKind::NewArray { .. }) {
        return SemanticExpression::map_operands(expression, &|item: Arc<SemanticExpression>| {
            replace(&item, map)
        });
    }
    let mut updated = owned(expression);
    match &mut updated.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = replace(left, map);
            let new_right = replace(right, map);
            *left = new_left;
            *right = new_right;
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = replace(operand, map);
            *operand = new_operand;
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver.as_ref().map(|receiver| replace(receiver, map));
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&replace(&Arc::new(item.clone()), map)))
                .collect();
            *receiver = new_receiver;
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&replace(&Arc::new(item.clone()), map)))
                .collect();
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = receiver.as_ref().map(|receiver| replace(receiver, map));
            *receiver = new_receiver;
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            let new_array = replace(array, map);
            let new_index = replace(index, map);
            let new_second = second.as_ref().map(|second| replace(second, map));
            let new_extra: Vec<SemanticExpression> = extra_indices
                .iter()
                .map(|item| owned(&replace(&Arc::new(item.clone()), map)))
                .collect();
            *array = new_array;
            *index = new_index;
            *second = new_second;
            *extra_indices = Arc::from(new_extra);
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&replace(&Arc::new(item.clone()), map)))
                .collect();
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::Dereference { pointer } => {
            let new_pointer = replace(pointer, map);
            *pointer = new_pointer;
        }
        SemanticExpressionKind::AddressOf { target } => {
            let new_target = replace(target, map);
            *target = new_target;
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            let new_count = replace(count, map);
            *count = new_count;
        }
        SemanticExpressionKind::Await { expression } => {
            let new_expression = replace(expression, map);
            *expression = new_expression;
        }
        _ => {}
    }
    Arc::new(updated)
}

/// C# `VectorRegisterView`。
fn vector_register_view(
    previous: &TypeConstraint,
    incoming: &TypeConstraint,
) -> Option<TypeConstraint> {
    let wide_float =
        |ty: &TypeConstraint| matches!(ty, TypeConstraint::Float { width, .. } if *width >= 64);
    if wide_float(previous) && matches!(incoming, TypeConstraint::ManagedValue { .. }) {
        return Some(incoming.clone());
    }
    if wide_float(incoming) && matches!(previous, TypeConstraint::ManagedValue { .. }) {
        return Some(previous.clone());
    }
    None
}

/// C# `ApplyPromotions`。
fn apply_promotions(
    block: &StructuredStatement,
    promotions: &HashMap<i32, TypeConstraint>,
    parts: Option<&PartsLookup>,
) -> StructuredStatement {
    if promotions.is_empty() {
        return block.clone();
    }
    promote_statement(block, promotions, parts)
}

/// C# `Promote(StructuredStatement, …)`。
fn promote_statement(
    statement: &StructuredStatement,
    promotions: &HashMap<i32, TypeConstraint>,
    parts: Option<&PartsLookup>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => StructuredStatementFactory::block(
            block_items(statement)
                .iter()
                .map(|item| promote_statement(item, promotions, parts))
                .collect::<Vec<_>>(),
        ),
        StructuredStatement::Semantic {
            statement,
            evidence,
        } => StructuredStatement::Semantic {
            statement: promote_semantic(statement, promotions, parts),
            evidence: evidence.clone(),
        },
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: promote_expr(condition, promotions, parts),
            then: Box::new(promote_statement(then, promotions, parts)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(promote_statement(otherwise, promotions, parts))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: promote_expr(condition, promotions, parts),
            body: Box::new(promote_statement(body, promotions, parts)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(promote_statement(body, promotions, parts)),
            condition: promote_expr(condition, promotions, parts),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => StructuredStatement::For {
            initializer: promote_semantic(initializer, promotions, parts),
            condition: promote_expr(condition, promotions, parts),
            iterator: promote_semantic(iterator, promotions, parts),
            body: Box::new(promote_statement(body, promotions, parts)),
            evidence: evidence.clone(),
            extra_initializers: if extra_initializers.is_empty() {
                extra_initializers.clone()
            } else {
                Arc::from(
                    extra_initializers
                        .iter()
                        .map(|item| promote_semantic(item, promotions, parts))
                        .collect::<Vec<_>>(),
                )
            },
            extra_iterators: if extra_iterators.is_empty() {
                extra_iterators.clone()
            } else {
                Arc::from(
                    extra_iterators
                        .iter()
                        .map(|item| promote_semantic(item, promotions, parts))
                        .collect::<Vec<_>>(),
                )
            },
        },
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: promote_expr(collection, promotions, parts),
            body: Box::new(promote_statement(body, promotions, parts)),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: promote_expr(initializer, promotions, parts),
            body: Box::new(promote_statement(body, promotions, parts)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| match item {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(promote_statement(body, promotions, parts)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => other.clone(),
                })
                .collect();
            StructuredStatement::Switch {
                selector: promote_expr(selector, promotions, parts),
                cases: Arc::from(new_cases),
                default: Box::new(promote_statement(default, promotions, parts)),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => {
            let new_catches: Arc<[CatchClause]> = if catches.is_empty() {
                catches.clone()
            } else {
                Arc::from(
                    catches
                        .iter()
                        .map(|clause| CatchClause {
                            body: Box::new(promote_statement(&clause.body, promotions, parts)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause
                                .filter
                                .as_ref()
                                .map(|filter| promote_expr(filter, promotions, parts)),
                        })
                        .collect::<Vec<_>>(),
                )
            };
            StructuredStatement::Try {
                body: Box::new(promote_statement(body, promotions, parts)),
                handler: Box::new(promote_statement(handler, promotions, parts)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: new_catches,
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(promote_statement(fin, promotions, parts))),
                is_fault: *is_fault,
            }
        }
        other => other.clone(),
    }
}

/// C# `Promote(SemanticStatement, …)`。
fn promote_semantic(
    statement: &SemanticStatement,
    promotions: &HashMap<i32, TypeConstraint>,
    parts: Option<&PartsLookup>,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let new_target = promote_expr(target, promotions, parts);
            let numeric_zero_promotion = local_id_of(target)
                .and_then(|id| promotions.get(&id))
                .filter(|_| is_numeric_zero(value))
                .cloned();
            let new_value = match numeric_zero_promotion {
                Some(vector) => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("Default"),
                        arguments: Arc::from(Vec::<SemanticExpression>::new()),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                        argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: vector,
                    evidence: value.evidence.clone(),
                }),
                None => promote_expr(value, promotions, parts),
            };
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: new_target,
                    value: new_value,
                },
                evidence: statement.evidence.clone(),
            }
        }
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: promote_expr(value, promotions, parts),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(promote_expr(value, promotions, parts)),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            is_rethrow,
        } => SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: promote_expr(value, promotions, parts),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

/// C# `Promote(SemanticExpression, …)`。
fn promote_expr(
    expression: &Arc<SemanticExpression>,
    promotions: &HashMap<i32, TypeConstraint>,
    parts: Option<&PartsLookup>,
) -> Arc<SemanticExpression> {
    // `load.compound_part(host, lane)` 在提升后就是宿主的第 lane 个字段。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "load.compound_part"
        && arguments.len() == 2
        && let Some(host_id) = local_id_of(&arguments[0])
        && let Some(vector) = promotions.get(&host_id)
        && let TypeConstraint::ManagedValue {
            ty: vector_type, ..
        } = vector
        && let Some(index) = try_lane(&arguments[1])
        && let Some(binding) = parts
            .and_then(|parts| parts.find_instance_field_by_layout_index(vector_type, index, None))
    {
        let mut host = arguments[0].clone();
        host.ty = vector.clone();
        return Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: binding.key,
                receiver: Some(Arc::new(host)),
                is_static: false,
            },
            ty: binding.ty,
            evidence: expression.evidence.clone(),
        });
    }

    let mut current = expression.clone();
    if let Some(id) = local_id_of(expression)
        && let Some(promoted) = promotions.get(&id)
    {
        let mut retyped = owned(expression);
        retyped.ty = promoted.clone();
        current = Arc::new(retyped);
    }

    if matches!(current.kind, SemanticExpressionKind::NewArray { .. }) {
        return SemanticExpression::map_operands(&current, &|item: Arc<SemanticExpression>| {
            promote_expr(&item, promotions, parts)
        });
    }
    let mut updated = owned(&current);
    match &mut updated.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = promote_expr(left, promotions, parts);
            let new_right = promote_expr(right, promotions, parts);
            *left = new_left;
            *right = new_right;
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = promote_expr(operand, promotions, parts);
            *operand = new_operand;
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver
                .as_ref()
                .map(|receiver| promote_expr(receiver, promotions, parts));
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&promote_expr(&Arc::new(item.clone()), promotions, parts)))
                .collect();
            *receiver = new_receiver;
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&promote_expr(&Arc::new(item.clone()), promotions, parts)))
                .collect();
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = receiver
                .as_ref()
                .map(|receiver| promote_expr(receiver, promotions, parts));
            *receiver = new_receiver;
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            let new_array = promote_expr(array, promotions, parts);
            let new_index = promote_expr(index, promotions, parts);
            let new_second = second
                .as_ref()
                .map(|second| promote_expr(second, promotions, parts));
            let new_extra: Vec<SemanticExpression> = extra_indices
                .iter()
                .map(|item| owned(&promote_expr(&Arc::new(item.clone()), promotions, parts)))
                .collect();
            *array = new_array;
            *index = new_index;
            *second = new_second;
            *extra_indices = Arc::from(new_extra);
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|item| owned(&promote_expr(&Arc::new(item.clone()), promotions, parts)))
                .collect();
            *arguments = Arc::from(new_arguments);
        }
        SemanticExpressionKind::Dereference { pointer } => {
            let new_pointer = promote_expr(pointer, promotions, parts);
            *pointer = new_pointer;
        }
        SemanticExpressionKind::AddressOf { target } => {
            let new_target = promote_expr(target, promotions, parts);
            *target = new_target;
        }
        SemanticExpressionKind::StackAlloc { count, .. } => {
            let new_count = promote_expr(count, promotions, parts);
            *count = new_count;
        }
        SemanticExpressionKind::Await { expression } => {
            let new_expression = promote_expr(expression, promotions, parts);
            *expression = new_expression;
        }
        _ => {}
    }
    Arc::new(updated)
}

/// C# `TryLane`：常量下标，`int` 非负或 `long` 在 `int` 范围内。
fn try_lane(lane: &SemanticExpression) -> Option<i32> {
    match &lane.kind {
        SemanticExpressionKind::Constant {
            value: ConstValue::I32(number),
            ..
        } if *number >= 0 => Some(*number),
        SemanticExpressionKind::Constant {
            value: ConstValue::I64(number),
            ..
        } if (0..=i64::from(i32::MAX)).contains(number) => Some(*number as i32),
        _ => None,
    }
}

/// C# `IsNumericZero`：`0 / 0L / 0UL / 0u / 0f / 0d` 字面量。
fn is_numeric_zero(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { value, .. } => match value {
            ConstValue::I32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        },
        _ => false,
    }
}

/// C# `Incompatible`。
fn incompatible(
    left: &TypeConstraint,
    right: &TypeConstraint,
    context: Option<&StructuredResugaringContext>,
) -> bool {
    let first = kind_of(left);
    let second = kind_of(right);
    if first == Kind::Other || second == Kind::Other {
        return false;
    }
    // 枚举在机器层就是整数（查找循环 / 连续 switch 先当 int、再当 E）。
    if (first == Kind::Enum && second == Kind::Integer)
        || (first == Kind::Integer && second == Kind::Enum)
    {
        return false;
    }
    if first != second {
        return true;
    }
    if !matches!(first, Kind::ManagedValue | Kind::ManagedReference) {
        return false;
    }
    let (Some(left_key), Some(right_key)) = (type_key_of(left), type_key_of(right)) else {
        return false;
    };
    if !TypeKey::same_definition(&left_key, &right_key) {
        return true;
    }
    // 相同泛型定义的不同闭合实例：仅当实参逐项一致（递归）或型变/继承可赋时兼容。
    if !left_key.arguments().is_empty()
        && !right_key.arguments().is_empty()
        && !same_closed_instantiation(&left_key, &right_key)
    {
        let declaring = context.map(|context| &context.semantic.method.declaring_type);
        let lookup = context.and_then(|context| context.field_lookup.as_ref());
        let assignable = lookup.is_some_and(|lookup| {
            lookup.is_assignable_to(&left_key, &right_key, declaring) == Some(true)
                || lookup.is_assignable_to(&right_key, &left_key, declaring) == Some(true)
        });
        return !assignable;
    }
    false
}

/// C# `SameClosedInstantiation`。
fn same_closed_instantiation(left: &TypeKey, right: &TypeKey) -> bool {
    if !TypeKey::same_definition(left, right) {
        return false;
    }
    if left.arguments().is_empty() || right.arguments().is_empty() {
        return true;
    }
    if left.arguments().len() != right.arguments().len() {
        return false;
    }
    left.arguments()
        .iter()
        .zip(right.arguments().iter())
        .all(|(l, r)| same_closed_instantiation(l, r))
}

/// C# `KindOf`。
fn kind_of(ty: &TypeConstraint) -> Kind {
    match ty {
        TypeConstraint::Integer { .. } => Kind::Integer,
        TypeConstraint::Float { .. } => Kind::Float,
        TypeConstraint::NativePointer { .. } | TypeConstraint::ManagedByRef { .. } => Kind::Pointer,
        TypeConstraint::ManagedReference { .. } => Kind::ManagedReference,
        TypeConstraint::ManagedValue { .. } => Kind::ManagedValue,
        TypeConstraint::Enum { .. } => Kind::Enum,
        _ => Kind::Other,
    }
}

/// C# `TypeKeyOf`。
fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
        _ => None,
    }
}

/// C# `EffectiveType`：Conflict/Unknown 且是 string 家族调用或字符串常量时按 string。
fn effective_type(expression: &SemanticExpression) -> TypeConstraint {
    let unusable = matches!(
        expression.ty,
        TypeConstraint::Conflict { .. } | TypeConstraint::Unknown { .. }
    ) || kind_of(&expression.ty) == Kind::Other;
    if !unusable {
        return expression.ty.clone();
    }
    let is_string_call = match &expression.kind {
        SemanticExpressionKind::Call { display_name, .. } => is_string_producer(display_name),
        _ => false,
    };
    let is_string_constant = matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Str(_),
            ..
        }
    );
    if is_string_call || is_string_constant {
        return TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
            evidence: expression.evidence.clone(),
        };
    }
    expression.ty.clone()
}

/// C# `IsStringProducer`。
fn is_string_producer(name: &str) -> bool {
    let tail = name.rsplit('.').next().unwrap_or(name);
    matches!(tail, "ToString" | "Concat" | "Format" | "Join" | "Intern")
}

/// C# `MaxId`。
fn max_id(statement: &StructuredStatement) -> i32 {
    let mut max = 0;
    collect_ids(statement, &mut max);
    max
}

fn collect_assign_ids(statement: &SemanticStatement, max: &mut i32) {
    for expression in SemanticExpressionWalk::all_statement(statement) {
        if let Some(id) = local_id_of(&expression) {
            *max = (*max).max(id);
        }
    }
}

/// C# `Collect`（条件、ForEach、Using、Try 的 catches/finally 照原式不收）。
fn collect_ids(statement: &StructuredStatement, max: &mut i32) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => collect_assign_ids(statement, max),
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_ids(item, max);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_ids(then, max);
            if let Some(otherwise) = otherwise {
                collect_ids(otherwise, max);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            collect_ids(body, max);
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            collect_assign_ids(initializer, max);
            collect_assign_ids(iterator, max);
            collect_ids(body, max);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect_ids(body, max);
                }
            }
            collect_ids(default, max);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_ids(body, max);
            collect_ids(handler, max);
        }
        _ => {}
    }
}

/// C# `StructuredSequentialTypeSplitPass : IStructuredResugaringPass`。
pub struct StructuredSequentialTypeSplitPass {
    /// 见文件头 NOTE(port)：值类型分量查找面槽位（默认 `None`）。
    parts: Option<PartsLookup>,
}

impl Default for StructuredSequentialTypeSplitPass {
    fn default() -> Self {
        Self { parts: None }
    }
}

impl StructuredSequentialTypeSplitPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): 槽位接线面（C# 无对应构造——C# 经 `context.FieldLookup`
    /// 向下转型取该面；Rust 侧由装配点把同一适配器的这一面单独传入）。
    pub fn with_lookups(parts: Option<PartsLookup>) -> Self {
        Self { parts }
    }
}

impl IStructuredResugaringPass for StructuredSequentialTypeSplitPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut next_local_id = max_id(&body) + 1;
        // C# `context.FieldLookup as IValueTypePartLookup`：槽位优先，缺位时回落到
        // `context.value_type_parts` 面（管道装配把同一适配器的该面单独传入）。
        let parts_face = self
            .parts
            .clone()
            .or_else(|| context.value_type_parts.clone());
        let result = rewrite_scope(
            &body,
            context,
            &HashSet::new(),
            &mut next_local_id,
            parts_face.as_ref(),
        );
        Box::new(result)
    }
}
