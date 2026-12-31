//! Port of `Khymics.Decompiler/Structuring/StructuredUnknownLoadPass.cs`
//! (967 lines): 按语句序列再折一次未知加载/存储（jump table 把 usage 页基址和
//! `load.unknown(页, 位移)` 拆到两个前驱，结构化抄进同一条 case 之后语义层那一轮
//! 已经跑过了），并删掉汇合后无人读的 klass 指针赋值。
//!
//! C# 的页恢复由同趟落地的 `UsagePageRecovery`（`super::usage_page_recovery`）
//! 承担，本文件只做片段折叠与到达定义记账。C# 从 `IInstanceFieldLookup` 向下
//! 转型取 `IUsageAddressLookup` / `IStaticFieldLookup` 在 Rust 无对应面，故两面
//! 经 `with_lookups` 槽位注入，内部统一收进 `Seeds`。
//!
//! NOTE(port): `Pipeline.SemanticPhaseRunner.HasUnresolvedLoads/HasUnresolvedStores`
//! 在 Rust 侧无对应实现，本文件以 `SemanticIntrinsicClassifier` 的谓词本地复刻
//! （`has_unresolved_loads` / `has_unresolved_stores`），与 C# 判定同源。
//! NOTE(port): C# `UnknownLoadFolding.Apply(method, lookup, seeded, state.Cursors,
//! state.Read)` 把整方法的字节游标表与读集合带进片段折叠；Rust 的
//! `UnknownLoadFolding::apply` 签名只有 (method, lookup, reaching)，`UnknownStoreFolding::apply`
//! 多一个恒为 `None` 的 memory 面——`FragmentState.cursors` / `.read` 仍按 C# 收集
//! 但无处传入（Rust 折叠实现片段内自收游标），行为差异如实保留在此。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticIntrinsicClassifier, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::access_path_folding::AccessPathFolding;
use crate::semantics::array_addressing::{ArrayAddressing, ArrayByteCursor};
use crate::semantics::runtime_structure_queries::RuntimeStructureQueries;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_definitions::SemanticDefinitions;
use crate::semantics::semantic_flow::SemanticFlow;
use crate::semantics::semantic_resolvers::{
    IInstanceFieldLookup, IStaticFieldLookup, IUsageAddressLookup,
};
use crate::semantics::unknown_load_folding::{UnknownLoadFolding, UnknownLoadFoldingResult};
use crate::semantics::unknown_store_folding::UnknownStoreFolding;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use super::usage_page_recovery::UsagePageRecovery;

#[allow(dead_code)]
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn walk_expr(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

/// C# `Dictionary<int, SemanticExpression> reaching`。
type Reaching = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `Dictionary<int, SemanticExpression?> typeInfos`。
type TypeInfos = IndexMap<i32, Option<Arc<SemanticExpression>>>;

/// C# 种子查找面（原由 `lookup is ...` 向下转型取得）。
struct Seeds<'a> {
    usages: Option<&'a (dyn IUsageAddressLookup + Send + Sync)>,
    statics: Option<&'a (dyn IStaticFieldLookup + Send + Sync)>,
}

/// C# `FragmentState` 记录。
#[allow(dead_code)]
struct FragmentState {
    cursors: HashMap<i32, ArrayByteCursor>,
    captured: HashSet<i32>,
    read: HashSet<i32>,
}

/// C# `StructuredUnknownLoadPass : IStructuredResugaringPass`。
pub struct StructuredUnknownLoadPass {
    usages: Option<Arc<dyn IUsageAddressLookup + Send + Sync>>,
    statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
}

impl Default for StructuredUnknownLoadPass {
    fn default() -> Self {
        Self {
            usages: None,
            statics: None,
        }
    }
}

impl StructuredUnknownLoadPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 装配槽位：usage 地址面与静态字段布局面（C# 从 `context.FieldLookup` 向下转型取得）。
    pub fn with_lookups(
        mut self,
        usages: Option<Arc<dyn IUsageAddressLookup + Send + Sync>>,
        statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
    ) -> Self {
        self.usages = usages;
        self.statics = statics;
        self
    }
}

impl IStructuredResugaringPass for StructuredUnknownLoadPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.clone() else {
            return body;
        };

        let mut pages: HashSet<u64> = HashSet::new();
        UsagePageRecovery::collect(&body, &mut pages);
        UsagePageRecovery::collect_method(&context.semantic, &mut pages);
        let captured = ExpressionInliningPass::captured_writes(&body);
        let mut type_infos: TypeInfos = IndexMap::new();
        UsagePageRecovery::collect_type_infos(&body, &mut type_infos, &captured);
        // 片段里看不见循环游标在别处的初值和步进：整方法的游标表带进每次片段折叠。
        // NOTE(port): Rust 折叠签名不收游标表/读集合（见文件头），这里仅按 C# 收集后存入状态。
        let state = FragmentState {
            cursors: ArrayAddressing::collect_byte_cursors(&context.semantic),
            captured,
            read: read_locals(&body),
        };
        let usages_face = self.usages.clone().or_else(|| context.usages.clone());
        let statics_face = self.statics.clone().or_else(|| context.statics.clone());
        let seeds = Seeds {
            usages: usages_face.as_deref(),
            statics: statics_face.as_deref(),
        };
        let rewritten = rewrite_block(
            &body,
            &lookup,
            &mut IndexMap::new(),
            &pages,
            &type_infos,
            &state,
            &seeds,
        );
        Box::new(drop_unused_klass_pointer_assigns(
            &rewritten,
            seeds.statics,
            &HashSet::new(),
        ))
    }
}

/// C# `ReadLocals`：整棵结构化树里被读过的局部（出现次数去掉作为赋值目标的那几次还剩的）。
fn read_locals(body: &StructuredStatement) -> HashSet<i32> {
    let mut counts = StructuredExpressionWalk::count_locals(body);
    for statement in StructuredExpressionWalk::semantics(body) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(count) = counts.get_mut(id)
        {
            *count -= 1;
        }
    }
    counts
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .map(|(id, _)| id)
        .collect()
}

/// C# `DropUnusedKlassPointerAssigns`（按汇合后的活跃变量、在臂内删无人读的 klass
/// 指针赋值；位移来自画像，不是写死的 184）。
fn drop_unused_klass_pointer_assigns(
    block: &StructuredStatement,
    statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    live_out: &HashSet<i32>,
) -> StructuredStatement {
    let mut live: HashSet<i32> = live_out.clone();
    let mut output: Vec<StructuredStatement> = Vec::new();
    let items = block_items(block);
    for index in (0..items.len()).rev() {
        if let Some(statement) = clean_klass_pointer_assigns(&items[index], statics, &mut live) {
            output.push(statement);
        }
    }
    output.reverse();
    StructuredStatementFactory::block(output)
}

/// C# `CleanKlassPointerAssigns`。
fn clean_klass_pointer_assigns(
    statement: &StructuredStatement,
    statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    live: &mut HashSet<i32>,
) -> Option<StructuredStatement> {
    if is_unused_klass_pointer_assign(statement, statics, live) {
        return None;
    }

    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } if matches!(&semantic.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. })) =>
        {
            if let SemanticStatementKind::Assign { target, value } = &semantic.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    live.remove(id);
                }
                add_reads_expr(value, live);
            }
            Some(statement.clone())
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let then_clean = drop_unused_klass_pointer_assigns(then, statics, live);
            let else_clean = otherwise
                .as_ref()
                .map(|els| drop_unused_klass_pointer_assigns(els, statics, live));
            add_reads_expr(condition, live);
            add_reads_stmt(&then_clean, live);
            if let Some(els) = &else_clean {
                add_reads_stmt(els, live);
            }
            Some(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(then_clean),
                otherwise: else_clean.map(Box::new),
                evidence: evidence.clone(),
            })
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|arm| match arm {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(drop_unused_klass_pointer_assigns(body, statics, live)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => drop_unused_klass_pointer_assigns(other, statics, live),
                })
                .collect();
            let fallback = drop_unused_klass_pointer_assigns(default, statics, live);
            add_reads_expr(selector, live);
            for arm in &new_cases {
                match arm {
                    StructuredStatement::SwitchCase { body, .. } => add_reads_stmt(body, live),
                    other => add_reads_stmt(other, live),
                }
            }
            add_reads_stmt(&fallback, live);
            Some(StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(new_cases),
                default: Box::new(fallback),
                evidence: evidence.clone(),
            })
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => {
            let mut carried: HashSet<i32> = live.clone();
            add_reads_expr(condition, &mut carried);
            add_reads_stmt(body, &mut carried);
            let body_clean = drop_unused_klass_pointer_assigns(body, statics, &carried);
            add_reads_expr(condition, live);
            add_reads_stmt(&body_clean, live);
            Some(StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(body_clean),
                evidence: evidence.clone(),
            })
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => {
            let mut carried: HashSet<i32> = live.clone();
            add_reads_expr(condition, &mut carried);
            add_reads_stmt(body, &mut carried);
            let body_clean = drop_unused_klass_pointer_assigns(body, statics, &carried);
            add_reads_expr(condition, live);
            add_reads_stmt(&body_clean, live);
            Some(StructuredStatement::DoWhile {
                body: Box::new(body_clean),
                condition: condition.clone(),
                evidence: evidence.clone(),
            })
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => {
            let mut carried: HashSet<i32> = live.clone();
            add_reads_expr(condition, &mut carried);
            if let Some((_, iterator_value)) = assign_parts(iterator) {
                add_reads_expr(&iterator_value, &mut carried);
            }
            add_reads_stmt(body, &mut carried);
            let body_clean = drop_unused_klass_pointer_assigns(body, statics, &carried);
            add_reads_expr(condition, live);
            if let Some((_, iterator_value)) = assign_parts(iterator) {
                add_reads_expr(&iterator_value, live);
            }
            add_reads_stmt(&body_clean, live);
            if let Some((init_target, _)) = assign_parts(initializer)
                && let SemanticExpressionKind::Local { id, .. } = &init_target.kind
            {
                live.remove(id);
            }
            if let Some((_, init_value)) = assign_parts(initializer) {
                add_reads_expr(&init_value, live);
            }
            Some(StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(body_clean),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            })
        }
        StructuredStatement::Block { .. } => {
            let cleaned = drop_unused_klass_pointer_assigns(statement, statics, live);
            add_reads_stmt(&cleaned, live);
            Some(cleaned)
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
            let body_clean = drop_unused_klass_pointer_assigns(body, statics, live);
            let handler_clean = drop_unused_klass_pointer_assigns(handler, statics, live);
            add_reads_stmt(&body_clean, live);
            add_reads_stmt(&handler_clean, live);
            Some(StructuredStatement::Try {
                body: Box::new(body_clean),
                handler: Box::new(handler_clean),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            })
        }
        _ => {
            add_reads_stmt(statement, live);
            Some(statement.clone())
        }
    }
}

/// C# `IsUnusedKlassPointerAssign`。
/// NOTE(port): C# `IsKlassPointerDisplacement(lookup, offset)` 从 lookup 向下转型
/// 取静态字段布局面；Rust 以槽位 statics 传入（无布局面时恒 false）。
fn is_unused_klass_pointer_assign(
    statement: &StructuredStatement,
    statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
    live: &HashSet<i32>,
) -> bool {
    let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
    else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return false;
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return false;
    };
    matches!(name.as_ref(), "load.unknown" | "load.compound")
        && arguments.len() >= 2
        && !live.contains(id)
        && SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| {
            RuntimeStructureQueries::is_klass_pointer_displacement(offset, statics)
        })
}

/// C# `AddReads(StructuredStatement, live)`。
fn add_reads_stmt(statement: &StructuredStatement, live: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            add_reads_semantic(semantic, live);
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                add_reads_stmt(child, live);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            add_reads_expr(condition, live);
            add_reads_stmt(then, live);
            if let Some(els) = otherwise {
                add_reads_stmt(els, live);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            add_reads_expr(condition, live);
            add_reads_stmt(body, live);
        }
        StructuredStatement::DoWhile {
            condition, body, ..
        } => {
            add_reads_expr(condition, live);
            add_reads_stmt(body, live);
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => {
            if let Some((_, init_value)) = assign_parts(initializer) {
                add_reads_expr(&init_value, live);
            }
            if let Some((init_target, _)) = assign_parts(initializer)
                && !matches!(init_target.kind, SemanticExpressionKind::Local { .. })
            {
                add_reads_expr(&init_target, live);
            }
            add_reads_expr(condition, live);
            if let Some((_, iterator_value)) = assign_parts(iterator) {
                add_reads_expr(&iterator_value, live);
            }
            add_reads_stmt(body, live);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            add_reads_expr(selector, live);
            for arm in cases.iter() {
                match arm {
                    StructuredStatement::SwitchCase { body, .. } => add_reads_stmt(body, live),
                    other => add_reads_stmt(other, live),
                }
            }
            add_reads_stmt(default, live);
        }
        StructuredStatement::Try { body, handler, .. } => {
            add_reads_stmt(body, live);
            add_reads_stmt(handler, live);
        }
        _ => {}
    }
}

/// C# `AddReads(SemanticStatement, live)`。
fn add_reads_semantic(statement: &SemanticStatement, live: &mut HashSet<i32>) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
        add_reads_expr(value, live);
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            add_reads_expr(target, live);
        }
        return;
    }

    for node in SemanticExpressionWalk::all_statement(statement) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            live.insert(*id);
        }
    }
}

/// C# `AddReads(SemanticExpression, live)`。
fn add_reads_expr(expression: &SemanticExpression, live: &mut HashSet<i32>) {
    for node in walk_expr(expression) {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            live.insert(*id);
        }
    }
}

/// 取 Assign 语句的 (目标, 值)；非 Assign 返回 None（C# 形参为 Assign 记录类型）。
fn assign_parts(
    statement: &SemanticStatement,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => Some((target.clone(), value.clone())),
        _ => None,
    }
}

/// C# `RewriteBlock`。
fn rewrite_block(
    block: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let mut output: Vec<StructuredStatement> = Vec::new();
    let mut run: Vec<StructuredStatement> = Vec::new();
    for statement in block_items(block) {
        if matches!(statement, StructuredStatement::Semantic { .. }) {
            run.push(statement);
            continue;
        }

        flush(
            &mut run,
            lookup,
            reaching,
            pages,
            type_infos,
            state,
            seeds,
            &mut output,
        );
        // 标签是汇合点：goto 过来的路径上没有直落这条路记下的定义。
        if matches!(statement, StructuredStatement::Label { .. }) {
            reaching.clear();
        }

        let rewritten = rewrite_nested(
            &statement, lookup, reaching, pages, type_infos, state, seeds,
        );
        output.push(rewritten);
        if !matches!(statement, StructuredStatement::Label { .. }) && has_label(&statement) {
            reaching.clear();
        }
    }

    flush(
        &mut run,
        lookup,
        reaching,
        pages,
        type_infos,
        state,
        seeds,
        &mut output,
    );
    StructuredStatementFactory::block(output)
}

/// C# `HasLabel`。
fn has_label(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(has_label),
        StructuredStatement::If {
            then, otherwise, ..
        } => has_label(then) || otherwise.as_ref().is_some_and(|other| has_label(other)),
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => has_label(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => has_label(body),
                other => has_label(other),
            }) || has_label(default)
        }
        StructuredStatement::Try { body, handler, .. } => has_label(body) || has_label(handler),
        _ => false,
    }
}

/// C# `RewriteNested`。
fn rewrite_nested(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => {
            rewrite_block(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::If { .. } => {
            rewrite_if(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::While { .. } => {
            rewrite_while(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::DoWhile { .. } => {
            rewrite_do_while(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::For { .. } => {
            rewrite_for(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::Switch { .. } => {
            rewrite_switch(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        StructuredStatement::Try { .. } => {
            rewrite_try(statement, lookup, reaching, pages, type_infos, state, seeds)
        }
        _ => statement.clone(),
    }
}

/// C# `RewriteIf`。
fn rewrite_if(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let StructuredStatement::If {
        condition,
        then,
        otherwise,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    let new_condition =
        fold_expression(condition, lookup, reaching, pages, type_infos, state, seeds);
    drop_by_ref(reaching, Some(condition));
    let new_then = rewrite_child(then, lookup, reaching, pages, type_infos, state, seeds);
    let new_else = otherwise
        .as_ref()
        .map(|els| rewrite_child(els, lookup, reaching, pages, type_infos, state, seeds));
    drop_writes(reaching, &new_then);
    if let Some(els) = &new_else {
        drop_writes(reaching, els);
    }

    StructuredStatement::If {
        condition: new_condition,
        then: Box::new(new_then),
        otherwise: new_else.map(Box::new),
        evidence: evidence.clone(),
    }
}

/// C# `RewriteWhile`。
fn rewrite_while(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let StructuredStatement::While {
        condition,
        body,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    let mut loop_reach = loop_carried_reaching(reaching, body);
    let new_condition = fold_expression(
        condition,
        lookup,
        &loop_reach,
        pages,
        type_infos,
        state,
        seeds,
    );
    drop_by_ref(&mut loop_reach, Some(condition));
    let new_body = rewrite_child(body, lookup, &loop_reach, pages, type_infos, state, seeds);
    drop_writes(reaching, &new_body);
    drop_by_ref(reaching, Some(condition));

    StructuredStatement::While {
        condition: new_condition,
        body: Box::new(new_body),
        evidence: evidence.clone(),
    }
}

/// C# `RewriteDoWhile`。
fn rewrite_do_while(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let StructuredStatement::DoWhile {
        body,
        condition,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    let mut body_reach = loop_carried_reaching(reaching, body);
    // 第二圈起，体看到的是上一圈条件求值之后的值。
    drop_by_ref(&mut body_reach, Some(condition));
    let new_body = rewrite_block(
        body,
        lookup,
        &mut body_reach,
        pages,
        type_infos,
        state,
        seeds,
    );
    let new_condition = fold_expression(
        condition,
        lookup,
        &body_reach,
        pages,
        type_infos,
        state,
        seeds,
    );
    drop_writes(reaching, &new_body);
    drop_by_ref(reaching, Some(condition));

    StructuredStatement::DoWhile {
        body: Box::new(new_body),
        condition: new_condition,
        evidence: evidence.clone(),
    }
}

/// C# `RewriteFor`。
fn rewrite_for(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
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
    let new_initializer = fold_assign(
        initializer,
        lookup,
        reaching,
        pages,
        type_infos,
        state,
        seeds,
    );
    let mut init_reach = reaching.clone();
    note_assign(&new_initializer, &mut init_reach);
    forget_loop_carried(&mut init_reach, body, iterator);
    let iterator_value = assign_parts(iterator).map(|(_, value)| value);
    drop_by_ref(&mut init_reach, iterator_value.as_ref());
    let new_condition = fold_expression(
        condition,
        lookup,
        &init_reach,
        pages,
        type_infos,
        state,
        seeds,
    );
    drop_by_ref(&mut init_reach, Some(condition));
    let new_body = rewrite_child(body, lookup, &init_reach, pages, type_infos, state, seeds);
    let new_iterator = fold_assign(
        iterator,
        lookup,
        &init_reach,
        pages,
        type_infos,
        state,
        seeds,
    );
    drop_writes(reaching, &new_body);
    drop_written_local(reaching, &new_initializer);
    drop_written_local(reaching, &new_iterator);
    let init_value = assign_parts(initializer).map(|(_, value)| value);
    drop_by_ref(reaching, init_value.as_ref());
    drop_by_ref(reaching, Some(condition));
    let orig_iterator_value = assign_parts(iterator).map(|(_, value)| value);
    drop_by_ref(reaching, orig_iterator_value.as_ref());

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

/// C# `LoopCarriedReaching`：循环体（或 for 的 iterator）会写的局部，入口初值不是回边之后的值。
fn loop_carried_reaching(reaching: &Reaching, body: &StructuredStatement) -> Reaching {
    let mut loop_reach = reaching.clone();
    drop_writes(&mut loop_reach, body);
    loop_reach
}

/// C# `ForgetLoopCarried`。
fn forget_loop_carried(
    reaching: &mut Reaching,
    body: &StructuredStatement,
    iterator: &SemanticStatement,
) {
    drop_writes(reaching, body);
    drop_written_local(reaching, iterator);
}

/// C# `RewriteSwitch`。
fn rewrite_switch(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let StructuredStatement::Switch {
        selector,
        cases,
        default,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    let new_selector = fold_expression(selector, lookup, reaching, pages, type_infos, state, seeds);
    drop_by_ref(reaching, Some(selector));

    let mut region_pages: HashSet<u64> = HashSet::new();
    UsagePageRecovery::collect(statement, &mut region_pages);
    let case_pages: &HashSet<u64> = if !region_pages.is_empty() {
        &region_pages
    } else {
        pages
    };
    let mut region_types: TypeInfos = IndexMap::new();
    UsagePageRecovery::collect_type_infos(statement, &mut region_types, &state.captured);
    let case_types: &TypeInfos = if !region_types.is_empty() {
        &region_types
    } else {
        type_infos
    };

    let new_cases: Vec<StructuredStatement> = cases
        .iter()
        .map(|arm| match arm {
            StructuredStatement::SwitchCase {
                matches,
                body,
                evidence: case_evidence,
                includes_default,
            } => StructuredStatement::SwitchCase {
                matches: matches.clone(),
                body: Box::new(rewrite_child(
                    body, lookup, reaching, case_pages, case_types, state, seeds,
                )),
                evidence: case_evidence.clone(),
                includes_default: *includes_default,
            },
            other => other.clone(),
        })
        .collect();
    let fallback = rewrite_child(
        default, lookup, reaching, case_pages, case_types, state, seeds,
    );
    for arm in &new_cases {
        match arm {
            StructuredStatement::SwitchCase { body, .. } => drop_writes(reaching, body),
            other => drop_writes(reaching, other),
        }
    }
    drop_writes(reaching, &fallback);

    StructuredStatement::Switch {
        selector: new_selector,
        cases: Arc::from(new_cases),
        default: Box::new(fallback),
        evidence: evidence.clone(),
    }
}

/// C# `RewriteTry`。
fn rewrite_try(
    statement: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    let StructuredStatement::Try {
        body,
        handler,
        evidence,
        exception,
        catch_type,
        is_finally,
        catches,
        finally,
        is_fault,
    } = statement
    else {
        return statement.clone();
    };
    let new_body = rewrite_child(body, lookup, reaching, pages, type_infos, state, seeds);
    let new_handler = rewrite_child(handler, lookup, reaching, pages, type_infos, state, seeds);
    drop_writes(reaching, &new_body);
    drop_writes(reaching, &new_handler);

    StructuredStatement::Try {
        body: Box::new(new_body),
        handler: Box::new(new_handler),
        evidence: evidence.clone(),
        exception: exception.clone(),
        catch_type: catch_type.clone(),
        is_finally: *is_finally,
        catches: catches.clone(),
        finally: finally.clone(),
        is_fault: *is_fault,
    }
}

/// C# `RewriteChild`。
fn rewrite_child(
    block: &StructuredStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> StructuredStatement {
    rewrite_block(
        block,
        lookup,
        &mut reaching.clone(),
        pages,
        type_infos,
        state,
        seeds,
    )
}

/// C# `Flush`。
fn flush(
    run: &mut Vec<StructuredStatement>,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &mut Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
    output: &mut Vec<StructuredStatement>,
) {
    if run.is_empty() {
        return;
    }

    let folded = fold(run, lookup, reaching, pages, type_infos, state, seeds);
    note_assigns(&folded, reaching, &state.captured);
    output.extend(folded);
    run.clear();
}

/// C# `Fold`：把一段连续语义语句句装成单块方法反复折叠。
/// NOTE(port): `AccessPathFolding.apply` 的 include_stores/include_loads 在 C# 取默认值
/// （真），已显式传入；`UnknownLoadFolding`/`UnknownStoreFolding` 的游标表/读集合
/// 参数在 Rust 签名中不存在（见文件头）。
fn fold(
    run: &[StructuredStatement],
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    _state: &FragmentState,
    seeds: &Seeds,
) -> Vec<StructuredStatement> {
    let evidence = run[0].evidence().clone();
    let dummy_type = TypeConstraint::Unknown {
        evidence: evidence.clone(),
    };
    let mut method = SemanticMethod::new(
        MethodKey::new(TypeKey::new("StructuredUnknownLoad", "", "Fragment"), "Run"),
        true,
        dummy_type,
        Vec::<SemanticExpression>::new(),
    );
    method.entry_block_id = 0;
    let statements: Vec<SemanticStatement> = run
        .iter()
        .filter_map(|item| match item {
            StructuredStatement::Semantic { statement, .. } => Some(statement.clone()),
            _ => None,
        })
        .collect();
    method.add_block(SemanticBlock::new(0, statements.clone()));
    let seeded = seeded_reaching(reaching, pages, type_infos, &statements, seeds);

    let mut current = method;
    let mut total_folded: i32 = 0;
    if has_unresolved_loads(&current) {
        let access_folded = AccessPathFolding::apply(
            current,
            Some(lookup.clone()),
            false,
            Some(&seeded),
            true,
            true,
        );
        current = access_folded.method;
        total_folded += access_folded.folded;
        let lanes_folded = AccessPathFolding::resolve_leftover_lane_reads(
            current,
            Some(lookup.clone()),
            None,
            Some(&seeded),
        );
        current = lanes_folded.method;
        total_folded += lanes_folded.folded;
    }

    if has_unresolved_loads(&current) {
        let loaded = UnknownLoadFolding::apply(
            current,
            Some(lookup.clone()),
            Some(&seeded),
            seeds.usages.map(|usages| usages as &dyn IUsageAddressLookup),
        );
        current = loaded.method;
        total_folded += loaded.folded;
        if loaded.folded > 0 && has_unresolved_loads(&current) {
            let loaded_again =
                UnknownLoadFolding::apply(
            current,
            Some(lookup.clone()),
            Some(&seeded),
            seeds.usages.map(|usages| usages as &dyn IUsageAddressLookup),
        );
            current = loaded_again.method;
            total_folded += loaded_again.folded;
        }

        if has_unresolved_loads(&current) {
            let lanes_after = AccessPathFolding::resolve_leftover_lane_reads(
                current,
                Some(lookup.clone()),
                None,
                Some(&seeded),
            );
            current = lanes_after.method;
            total_folded += lanes_after.folded;
        }
    }

    if has_unresolved_stores(&current) {
        let stored = UnknownStoreFolding::apply(current, Some(lookup.clone()), Some(&seeded), None);
        current = stored.method;
        total_folded += stored.folded;
    }

    if total_folded == 0 {
        return run.to_vec();
    }

    match current.blocks.first() {
        Some(block) => block
            .statements
            .iter()
            .map(|statement| StructuredStatement::Semantic {
                statement: statement.clone(),
                evidence: statement.evidence.clone(),
            })
            .collect(),
        None => run.to_vec(),
    }
}

/// C# `FoldExpression`。
fn fold_expression(
    expression: &Arc<SemanticExpression>,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    _state: &FragmentState,
    seeds: &Seeds,
) -> Arc<SemanticExpression> {
    let evidence = expression.evidence.clone();
    let dummy_type = TypeConstraint::Unknown {
        evidence: evidence.clone(),
    };
    let mut method = SemanticMethod::new(
        MethodKey::new(
            TypeKey::new("StructuredUnknownLoad", "", "Fragment"),
            "Expr",
        ),
        true,
        dummy_type,
        Vec::<SemanticExpression>::new(),
    );
    method.entry_block_id = 0;
    method.add_block(SemanticBlock::new(
        0,
        vec![SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(expression.clone()),
            },
            evidence: evidence.clone(),
        }],
    ));
    if !has_unresolved_loads(&method) {
        return expression.clone();
    }

    let mut seeded = reaching.clone();
    // 式子自己按引用交出去的局部：读到的是调用写的值，不是之前的定义。
    drop_by_ref(&mut seeded, Some(expression));
    UsagePageRecovery::seed_expression(seeds.usages, seeds.statics, pages, &mut seeded, expression);
    UsagePageRecovery::seed_type_infos_expression(
        seeds.usages,
        seeds.statics,
        pages,
        type_infos,
        &mut seeded,
        expression,
    );
    let access_folded = AccessPathFolding::apply(
        method,
        Some(lookup.clone()),
        false,
        Some(&seeded),
        true,
        true,
    );
    let lanes_folded = AccessPathFolding::resolve_leftover_lane_reads(
        access_folded.method,
        Some(lookup.clone()),
        None,
        Some(&seeded),
    );
    let after_access = lanes_folded.method;
    let once = if has_unresolved_loads(&after_access) {
        UnknownLoadFolding::apply(
            after_access,
            Some(lookup.clone()),
            Some(&seeded),
            seeds.usages.map(|usages| usages as &dyn IUsageAddressLookup),
        )
    } else {
        UnknownLoadFoldingResult {
            method: after_access,
            folded: 0,
        }
    };
    if access_folded.folded + lanes_folded.folded + once.folded == 0 {
        return expression.clone();
    }

    let mut final_method = if has_unresolved_loads(&once.method) {
        UnknownLoadFolding::apply(
            once.method,
            Some(lookup.clone()),
            Some(&seeded),
            seeds.usages.map(|usages| usages as &dyn IUsageAddressLookup),
        ).method
    } else {
        once.method
    };
    if has_unresolved_loads(&final_method) {
        final_method = AccessPathFolding::resolve_leftover_lane_reads(
            final_method,
            Some(lookup.clone()),
            None,
            Some(&seeded),
        )
        .method;
    }
    match final_method
        .blocks
        .first()
        .and_then(|block| block.statements.first())
    {
        Some(SemanticStatement {
            kind: SemanticStatementKind::Return { value: Some(value) },
            ..
        }) => value.clone(),
        _ => expression.clone(),
    }
}

/// C# `SeededReaching`。
fn seeded_reaching(
    reaching: &Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    statements: &[SemanticStatement],
    seeds: &Seeds,
) -> Reaching {
    let mut seeded = reaching.clone();
    UsagePageRecovery::seed(seeds.usages, seeds.statics, pages, &mut seeded, statements);
    UsagePageRecovery::seed_type_infos(
        seeds.usages,
        seeds.statics,
        pages,
        type_infos,
        &mut seeded,
        statements,
    );
    seeded
}

/// C# `FoldAssign`。
fn fold_assign(
    assign: &SemanticStatement,
    lookup: &Arc<dyn IInstanceFieldLookup>,
    reaching: &Reaching,
    pages: &HashSet<u64>,
    type_infos: &TypeInfos,
    state: &FragmentState,
    seeds: &Seeds,
) -> SemanticStatement {
    let Some((target, value)) = assign_parts(assign) else {
        return assign.clone();
    };
    let folded_value = fold_expression(&value, lookup, reaching, pages, type_infos, state, seeds);
    if StructuralEquality::equal_expression(&folded_value, &value) {
        assign.clone()
    } else {
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target,
                value: folded_value,
            },
            evidence: assign.evidence.clone(),
        }
    }
}

/// C# `NoteAssigns`。
fn note_assigns(
    statements: &[StructuredStatement],
    reaching: &mut Reaching,
    captured: &HashSet<i32>,
) {
    for statement in statements {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            continue;
        };

        for root in SemanticExpressionWalk::roots(semantic) {
            drop_by_ref(reaching, Some(&root));
        }

        if let SemanticStatementKind::Assign { target, .. } = &semantic.kind {
            if SemanticExpressionWalk::all_statement(semantic).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if captured.contains(id))
            }) {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    reaching.shift_remove(id);
                }
                continue;
            }

            note_assign(semantic, reaching);
        }
    }
}

/// C# `DropByRef`：作为引用实参交给调用的局部，之前记的定义作废。
fn drop_by_ref(reaching: &mut Reaching, expression: Option<&Arc<SemanticExpression>>) {
    let Some(expression) = expression else {
        return;
    };

    for id in SemanticFlow::by_ref_locals(expression) {
        reaching.shift_remove(&id);
    }
}

/// C# `NoteAssign`。
fn note_assign(assign: &SemanticStatement, reaching: &mut Reaching) {
    let SemanticStatementKind::Assign { target, value } = &assign.kind else {
        return;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return;
    };

    // `p = p + 8` 是递推：记成定义会让地址剥离绕回自己。
    if SemanticDefinitions::is_recurrence(*id, value) {
        reaching.shift_remove(id);
        return;
    }

    reaching.insert(*id, value.clone());
}

/// C# `DropWrites`。
fn drop_writes(reaching: &mut Reaching, block: &StructuredStatement) {
    let mut written: HashSet<i32> = HashSet::new();
    collect_assigned(block, &mut written);
    for id in written {
        reaching.shift_remove(&id);
    }
}

/// C# `DropWrittenLocal`。
fn drop_written_local(reaching: &mut Reaching, assign: &SemanticStatement) {
    if let SemanticStatementKind::Assign { target, .. } = &assign.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        reaching.shift_remove(id);
    }
}

/// C# `CollectAssigned`。
fn collect_assigned(statement: &StructuredStatement, ids: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            ..
        } => {
            if let SemanticStatementKind::Assign { target, .. } = &semantic.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                ids.insert(*id);
            }

            for root in SemanticExpressionWalk::roots(semantic) {
                for id in SemanticFlow::by_ref_locals(&root) {
                    ids.insert(id);
                }
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect_assigned(child, ids);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            for id in SemanticFlow::by_ref_locals(condition) {
                ids.insert(id);
            }
            collect_assigned(then, ids);
            if let Some(els) = otherwise {
                collect_assigned(els, ids);
            }
        }
        StructuredStatement::While {
            condition, body, ..
        } => {
            for id in SemanticFlow::by_ref_locals(condition) {
                ids.insert(id);
            }
            collect_assigned(body, ids);
        }
        StructuredStatement::DoWhile {
            condition, body, ..
        } => {
            for id in SemanticFlow::by_ref_locals(condition) {
                ids.insert(id);
            }
            collect_assigned(body, ids);
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } => {
            if let Some((init_target, _)) = assign_parts(initializer)
                && let SemanticExpressionKind::Local { id, .. } = &init_target.kind
            {
                ids.insert(*id);
            }

            if let Some((step_target, step_value)) = assign_parts(iterator) {
                if let SemanticExpressionKind::Local { id, .. } = &step_target.kind {
                    ids.insert(*id);
                }
                for id in SemanticFlow::by_ref_locals(&step_value) {
                    ids.insert(id);
                }
            }

            for id in SemanticFlow::by_ref_locals(condition) {
                ids.insert(id);
            }
            collect_assigned(body, ids);
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            for id in SemanticFlow::by_ref_locals(selector) {
                ids.insert(id);
            }
            for arm in cases.iter() {
                match arm {
                    StructuredStatement::SwitchCase { body, .. } => collect_assigned(body, ids),
                    other => collect_assigned(other, ids),
                }
            }
            collect_assigned(default, ids);
        }
        StructuredStatement::Try { body, handler, .. } => {
            collect_assigned(body, ids);
            collect_assigned(handler, ids);
        }
        _ => {}
    }
}

/// NOTE(port): C# `SemanticPhaseRunner.HasUnresolvedLoads` 的本地复刻（见文件头）。
fn has_unresolved_loads(method: &SemanticMethod) -> bool {
    let mut found = false;
    'blocks: for block in &method.blocks {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                if !found
                    && node
                        .intrinsic_kind()
                        .is_some_and(SemanticIntrinsicClassifier::is_unresolved_load)
                {
                    found = true;
                }
            });
            if found {
                break 'blocks;
            }
        }
    }
    found
}

/// NOTE(port): C# `SemanticPhaseRunner.HasUnresolvedStores` 的本地复刻（见文件头）。
fn has_unresolved_stores(method: &SemanticMethod) -> bool {
    method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .any(|statement| match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => statement
                .store_intrinsic_kind()
                .is_some_and(SemanticIntrinsicClassifier::is_unresolved_store),
            SemanticStatementKind::Expression { value } => value
                .intrinsic_kind()
                .is_some_and(SemanticIntrinsicClassifier::is_unresolved_store),
            _ => false,
        })
}
