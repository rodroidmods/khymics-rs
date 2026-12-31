//! Port of `Khymics.Decompiler/Semantics/CalleeOutlining.InlinedConstructors.cs` (partial).
//!
//! 内联的无参构造体（字段初始化器）：分配处与派生类构造入口处删掉与模板对上的那几句写。
//! 模板只能是直线的若干句「this 上的值类型字段链 = 值」；在调用方找到同一条字段链、同一个值的
//! 第一次写，全找到才删。派生类构造沿基类链逐层做。
//!
//! NOTE(port): 本文件是 `CalleeOutliningFolding` 的 partial 续篇（中心文件在
//! `callee_outlining.rs`，F3）。`Trace`/`TraceLevel` 在中心文件，尚未落地——这里以
//! `IL2CPP_TRACE_OUTLINE` 环境变量本地镜像。`StructuralEquality.Equal` 尚未落地，
//! `SameStoredValue` 的非恒定分支用 foundation `SemanticDefinitions::structurally_equal`。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::callee_outlining::CalleeOutliningFolding;
use super::callee_outlining_facts::ICalleeOutliningFacts;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;

const MAX_CONSTRUCTOR_CHAIN: i32 = 8;

#[derive(Clone)]
struct ConstructorStore {
    path: Vec<String>,
    value: Arc<SemanticExpression>,
}

impl CalleeOutliningFolding {
    /// 访问器折回之前也做一次：构造体对 this 的写若配得上 setter，那一步会先把它们写成 setter 调用。
    pub fn drop_inlined_constructors(
        method: SemanticMethod,
        facts: Option<&dyn ICalleeOutliningFacts>,
    ) -> SemanticMethod {
        match facts {
            None => method,
            Some(_facts) if method.blocks.is_empty() => method,
            Some(facts) => {
                let trace = crate::cached_env!("IL2CPP_TRACE_ZEROED") == Some("1");
                let started = std::time::Instant::now();
                let result = Self::drop_inlined_parameterless_constructors(method, facts).0;
                if trace && started.elapsed().as_millis() > 20 {
                    eprintln!(
                        "[drop-inlined-ctors] {} {}ms",
                        result.method,
                        started.elapsed().as_millis()
                    );
                }
                result
            }
        }
    }

    fn drop_inlined_parameterless_constructors(
        method: SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
    ) -> (SemanticMethod, i32) {
        let mut dropped = 0;
        let mut blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors: IndexMap<i32, Vec<i32>> = SemanticFlow::predecessors(&method, true, None)
            .into_iter()
            .map(|(id, preds)| (id, preds))
            .collect();
        let mut changed = false;
        let mut templates: IndexMap<TypeKey, Option<Vec<ConstructorStore>>> = IndexMap::new();

        // 分配处的 new T()。
        let method_block_ids: Vec<i32> = method.blocks.iter().map(|block| block.id).collect();
        for block_id in &method_block_ids {
            let mut index = 0;
            while index < blocks[block_id].statements.len() {
                let candidate = match &blocks[block_id].statements[index].kind {
                    SemanticStatementKind::Assign { target, value } => {
                        match (&target.kind, &value.kind, &value.ty) {
                            (
                                SemanticExpressionKind::Local { id, .. },
                                SemanticExpressionKind::NewObject {
                                    object_type,
                                    arguments,
                                    ..
                                },
                                TypeConstraint::ManagedReference { .. },
                            ) if arguments.is_empty() => Some((*id, object_type.clone())),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some((created_id, ty)) = candidate else {
                    index += 1;
                    continue;
                };
                for owner in Self::constructor_chain(&ty, facts) {
                    let template = Self::template(&method.method, &owner, facts, &mut templates);
                    let Some(template) = template else {
                        trace_outline(
                            2,
                            &method,
                            &format!(
                                "new {}：{} 的无参构造不是字段初始化的形状",
                                ty.name, owner.name
                            ),
                        );
                        break;
                    };
                    if template.is_empty() {
                        continue;
                    }
                    let is_root = |expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == created_id);
                    if !Self::drop_stores(
                        &mut blocks,
                        &predecessors,
                        *block_id,
                        index + 1,
                        &is_root,
                        &template,
                        facts,
                    ) {
                        trace_outline(
                            2,
                            &method,
                            &format!(
                                "new {}：{} 的无参构造（{} 句）在分配之后对不上",
                                ty.name,
                                owner.name,
                                template.len()
                            ),
                        );
                        break;
                    }
                    trace_outline(
                        1,
                        &method,
                        &format!(
                            "删掉 new {} 之后内联的构造 {}（{} 句）",
                            ty.name,
                            owner.name,
                            template.len()
                        ),
                    );
                    changed = true;
                    dropped += 1;
                }
                index += 1;
            }
        }

        // 派生类的实例构造：入口块里内联进来的基类无参构造。
        if !method.is_static
            && method.method.name.as_ref() == ".ctor"
            && blocks.contains_key(&method.entry_block_id)
            && !Self::calls_base_constructor(&method)
            && let Some(base_type) = facts.base_type(&method.method.declaring_type)
        {
            for owner in Self::constructor_chain(&base_type, facts) {
                let template = Self::template(&method.method, &owner, facts, &mut templates);
                let Some(template) = template else {
                    trace_outline(
                        2,
                        &method,
                        &format!("基类 {} 的无参构造不是字段初始化的形状", owner.name),
                    );
                    break;
                };
                if template.is_empty() {
                    continue;
                }
                let is_root = |expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0);
                if !Self::drop_stores(
                    &mut blocks,
                    &predecessors,
                    method.entry_block_id,
                    0,
                    &is_root,
                    &template,
                    facts,
                ) {
                    trace_outline(
                        2,
                        &method,
                        &format!(
                            "基类 {} 的无参构造（{} 句）在入口对不上",
                            owner.name,
                            template.len()
                        ),
                    );
                    break;
                }
                trace_outline(
                    1,
                    &method,
                    &format!("删掉内联的基类构造 {}（{} 句）", owner.name, template.len()),
                );
                changed = true;
                dropped += 1;
            }
        }

        if changed {
            let rewritten: IndexMap<i32, SemanticBlock> = blocks;
            (
                SemanticReachability::keep_reachable(&method, &rewritten),
                dropped,
            )
        } else {
            (method, dropped)
        }
    }

    /// 类型自己，再沿基类链往上（构造体可能没有把基类构造内联进去，调用方却内联了）。
    pub(crate) fn constructor_chain(
        ty: &TypeKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Vec<TypeKey> {
        let mut result = Vec::new();
        let mut current = Some(ty.clone());
        for _ in 0..MAX_CONSTRUCTOR_CHAIN {
            let Some(next) = current else { break };
            current = facts.base_type(&next);
            result.push(next);
        }
        result
    }

    /// 体里还留着对 this 的构造调用：基类构造没被内联（或带了实参），不是这里的形状。
    pub(crate) fn calls_base_constructor(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::roots)
            .flat_map(|root| SemanticExpressionWalk::all(Some(&root)))
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Call { method: Some(m), receiver: Some(receiver), .. }
                    if m.name.as_ref() == ".ctor"
                        && matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0))
            })
    }

    /// 类型的无参实例构造当模板：直线体里只有 this 上值类型字段链的写（与 return）。
    fn template(
        caller: &MethodKey,
        ty: &TypeKey,
        facts: &dyn ICalleeOutliningFacts,
        cache: &mut IndexMap<TypeKey, Option<Vec<ConstructorStore>>>,
    ) -> Option<Vec<ConstructorStore>> {
        if let Some(known) = cache.get(ty) {
            return known.clone();
        }
        let mut stores: Option<Vec<ConstructorStore>> = None;
        let body = facts
            .constructors(caller, ty)
            .into_iter()
            // 有实参形参的构造不可能是字段初始化模板：元数据里就能判掉，不必为它做一次完整提升。
            .filter(|candidate| !facts.constructor_has_parameters(candidate))
            .find_map(|candidate| facts.body(&candidate))
            .filter(|body| {
                body.parameters.iter().all(|parameter| {
                    matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
                })
            });
        if let Some(body) = &body
            && let Some(statements) = Self::straight_line(body)
        {
            let mut collected: Vec<ConstructorStore> = Vec::new();
            let mut pure_constants: IndexMap<i32, SemanticExpression> = IndexMap::new();
            let mut valid = true;
            for statement in &statements {
                match &statement.kind {
                    SemanticStatementKind::Return { value: None } => continue,
                    // 基类的无参构造调用：内联进来后那几句写就在它后面。
                    SemanticStatementKind::Expression { value }
                        if matches!(&value.kind, SemanticExpressionKind::Call { method: Some(m), receiver: Some(receiver), arguments, .. }
                            if m.name.as_ref() == ".ctor"
                                && matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
                                && arguments.is_empty()) =>
                    {
                        continue;
                    }
                    // 直线体里只存纯常量的临时局部：记录并代进后续字段写。
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                            && matches!(value.kind, SemanticExpressionKind::Constant { .. }) =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            unreachable!()
                        };
                        pure_constants.insert(*id, (**value).clone());
                        continue;
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        let is_this = |expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0);
                        match Self::store_path(target, &is_this, facts) {
                            Some(path) => {
                                let resolved_value = if pure_constants.is_empty() {
                                    value.clone()
                                } else {
                                    SemanticExpressionMap::map(
                                        value.clone(),
                                        &|node: Arc<SemanticExpression>| match &node.kind {
                                            SemanticExpressionKind::Local { id, .. } => {
                                                pure_constants
                                                    .get(id)
                                                    .map(|c| Arc::new(c.clone()))
                                                    .unwrap_or(node)
                                            }
                                            _ => node,
                                        },
                                    )
                                };
                                collected.push(ConstructorStore {
                                    path,
                                    value: resolved_value,
                                });
                            }
                            None => {
                                if trace_level() >= 2 {
                                    eprintln!(
                                        "[outline] {} 的无参构造里不是 this 上字段链的写：{:?}",
                                        ty, statement
                                    );
                                }
                                valid = false;
                                break;
                            }
                        }
                    }
                    _ => {
                        if trace_level() >= 2 {
                            eprintln!(
                                "[outline] {} 的无参构造里不是 this 上字段链的写：{:?}",
                                ty, statement
                            );
                        }
                        valid = false;
                        break;
                    }
                }
            }
            if valid {
                stores = Some(collected);
            }
        } else if trace_level() >= 2 {
            eprintln!(
                "[outline] {} 的无参构造{}",
                ty,
                if body.is_none() {
                    "拿不到体"
                } else {
                    "不是直线体"
                }
            );
        }

        cache.insert(ty.clone(), stores.clone());
        stores
    }

    /// 入口起一直无条件跳到底、走遍所有块的体：这几块的语句，不含跳转。
    fn straight_line(body: &SemanticMethod) -> Option<Vec<SemanticStatement>> {
        let blocks: IndexMap<i32, SemanticBlock> = body
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut current = body.entry_block_id;
        loop {
            let Some(block) = blocks.get(&current) else {
                return None;
            };
            if !visited.insert(current) {
                return None;
            }
            match block.statements.last() {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block },
                    ..
                }) => {
                    let next = *target_block;
                    statements.extend(
                        block.statements[..block.statements.len() - 1]
                            .iter()
                            .cloned(),
                    );
                    current = next;
                }
                _ => {
                    statements.extend(block.statements.iter().cloned());
                    return if visited.len() == blocks.len() {
                        Some(statements)
                    } else {
                        None
                    };
                }
            }
        }
    }

    /// 从 `block_id` 的 `start` 起往下记每条字段链第一次被写的那句；模板每一句都找到同链同值的写才删。
    #[allow(clippy::too_many_arguments)]
    fn drop_stores(
        blocks: &mut IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        block_id: i32,
        start: usize,
        is_root: &dyn Fn(&SemanticExpression) -> bool,
        template: &[ConstructorStore],
        facts: &dyn ICalleeOutliningFacts,
    ) -> bool {
        let mut first: IndexMap<Vec<String>, (i32, usize, Arc<SemanticExpression>)> =
            IndexMap::new();
        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut current = block_id;
        // 模板要的每条字段链都找到第一次写就可以停：再往后扫不会改结果，
        // 而每个 `new T()` 都从头扫到根被用到是 O(候选 × 块长)。
        let template_paths: IndexSet<&Vec<String>> =
            template.iter().map(|store| &store.path).collect();
        let mut remaining = template_paths.len();
        let mut complete = false;
        {
            loop {
                if !visited.insert(current) {
                    break;
                }
                let Some(block) = blocks.get(&current) else {
                    break;
                };
                let mut stopped = false;
                let from = if current == block_id { start } else { 0 };
                for index in from..block.statements.len() {
                    let statement = &block.statements[index];
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let Some(path) = Self::store_path(target, is_root, facts)
                        && !Self::mentions(value, is_root)
                    {
                        if !first.contains_key(&path) {
                            if template_paths.contains(&path) {
                                remaining -= 1;
                            }
                            first.insert(path, (current, index, value.clone()));
                        }
                        if remaining == 0 {
                            complete = true;
                            break;
                        }
                        continue;
                    }
                    // 分配之后紧跟的无参构造调用：内联进来的那几句写就在它后面。
                    if let SemanticStatementKind::Expression { value } = &statement.kind
                        && matches!(&value.kind, SemanticExpressionKind::Call { method: Some(m), receiver: Some(constructed), arguments, .. }
                            if m.name.as_ref() == ".ctor" && arguments.is_empty() && is_root(constructed))
                    {
                        continue;
                    }
                    let mentions_root =
                        SemanticExpressionWalk::any_statement(statement, &mut |node| {
                            is_root(node)
                        });
                    if mentions_root {
                        stopped = true;
                        break;
                    }
                }

                if complete {
                    break;
                }
                let next = match block.statements.last() {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Branch { target_block },
                        ..
                    }) => *target_block,
                    _ => break,
                };
                if stopped
                    || predecessors
                        .get(&next)
                        .is_none_or(|incoming| incoming.len() != 1)
                {
                    break;
                }
                current = next;
            }
        }

        let mut removed: IndexSet<(i32, usize)> = IndexSet::new();
        for store in template {
            let Some((site_block, site_index, site_value)) = first.get(&store.path) else {
                return false;
            };
            if !Self::same_stored_value(site_value, &store.value)
                || !removed.insert((*site_block, *site_index))
            {
                return false;
            }
        }

        let touched_blocks: Vec<i32> = removed
            .iter()
            .map(|(block, _)| *block)
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect();
        for touched in touched_blocks {
            let kept: Vec<SemanticStatement> = blocks[&touched]
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !removed.contains(&(touched, *index)))
                .map(|(_, statement)| statement.clone())
                .collect();
            let exception_successors = blocks[&touched].exception_successors.clone();
            blocks.insert(
                touched,
                SemanticBlock {
                    id: touched,
                    statements: Arc::from(kept),
                    exception_successors,
                },
            );
        }
        true
    }

    /// 同一个存进去的值。常量按位型比；其余结构相等。
    /// NOTE(port): C# 非恒定分支走 `StructuralEquality.Equal`（未落地），用 foundation
    /// `SemanticDefinitions::structurally_equal`（忽略 evidence/宽度）。
    fn same_stored_value(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        if let (
            SemanticExpressionKind::Constant { value: first, .. },
            SemanticExpressionKind::Constant { value: second, .. },
        ) = (&left.kind, &right.kind)
            && let (Some(a), Some(b)) = (Self::bits(first), Self::bits(second))
        {
            return a == b;
        }
        SemanticDefinitions::structurally_equal(left, right)
    }

    fn bits(value: &ConstValue) -> Option<i64> {
        match value {
            ConstValue::F64(number) => Some(number.to_bits() as i64),
            ConstValue::F32(number) => Some(i64::from(number.to_bits())),
            ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
            _ => SemanticConstants::try_int64_value(value),
        }
    }

    fn mentions(
        expression: &Arc<SemanticExpression>,
        is_root: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        SemanticExpressionWalk::any(Some(expression), &mut |node| is_root(node))
    }

    /// 字段链 `root.f.g`（中间各层是值类型）每层的 metadata 字段身份；根不对、或有一层查不到时为 null。
    fn store_path(
        target: &Arc<SemanticExpression>,
        is_root: &dyn Fn(&SemanticExpression) -> bool,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Vec<String>> {
        let mut path: Vec<String> = Vec::new();
        let mut current = target.clone();
        loop {
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &current.kind
            else {
                return None;
            };
            let member = facts.resolve_field(key)?;
            path.push(member.identity());
            if is_root(receiver) {
                path.reverse();
                return Some(path);
            }
            if !matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                return None;
            }
            current = receiver.clone();
        }
    }
}

/// NOTE(port): 中心文件的 `TraceLevel`/`Trace` 尚未落地，这里本地镜像（`IL2CPP_TRACE_OUTLINE`）。
fn trace_level() -> i32 {
    crate::cached_env!("IL2CPP_TRACE_OUTLINE")
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(0)
}

fn trace_outline(level: i32, method: &SemanticMethod, message: &str) {
    if trace_level() >= level {
        eprintln!("[outline] {}: {}", method.method, message);
    }
}
