//! Port of `Khymics.Decompiler/Semantics/DisplayClassLambdaFolding.Scalarize.cs`
//! (partial sibling of `display_class_lambda_folding.rs`).
//!
//! 已落地：`SplitDisplayClassWebs`（86–459）、`Scalarize` 主体（465–627）、
//! `NextScalarLocalId` / `TryForwardedValue` / `DropBaseConstructorCalls`、
//! 扫描（`ScanDisplayUses` / `BarrierPlumbing` / `ScanStatement` /
//! `ScanExpression` / `ScanTarget`）、闭包体检查（`AnalyzeClosures` /
//! `VisitClosureStatements` / `MarkClosureWrite` / `VisitClosureExpression`）、
//! `RewriteHost` / `InitializeUnassignedCaptures` /
//! `FindLoopOuterCapturedLocals`（1341–1640）。
//!
//! NOTE(port): 公共签名按 stub 保留为 `scalarize(method)`，与 C# 的
//! `Scalarize(method, closures, excluded)` 不同；完整主体在私有
//! `scalarize_inner(method, closures, excluded)` 里，公共入口以
//! `closures = None`、`excluded = {}` 调用（闭包体解析不出 → 全拒绝），
//! 因此经此入口恒不改写。`ScalarizationResult` 按 stub 只带 `method`，
//! C# 的 `Captures` / `Locals` 在 `scalarize_inner` 返回值里保留给将来接线。
//! NOTE(port): 少数 central-file 的小助手（`SingleAssignments` 5020、
//! `IsDisplayClassAllocation` 2464、`MethodUsage` 2372、`TryParseMethodUsageType`
//! 2643、`TryUsageName` 3041、`TryCapture` 3531、`IsThis` 3670、
//! `IsLocalFunctionDeclaration` 467、`TraceClosure` 2218 及 `s_traceClosure`）
//! central Rust 尚未落地，这里按原文在同一 impl 上以 `pub(crate)` 落地，
//! central 补完后应删除此处重复定义。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::inlined_accessors::InlinedAccessorPurity;
use super::lambda_container_names::LambdaContainerNames;
use super::semantic_dump::SemanticDump;
use super::semantic_flow::DefiniteAssignment;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IClosureMethodResolver;

/// 一个显示类字段的事实。
#[derive(Clone, Debug)]
pub struct DisplayFieldFacts {
    pub name: Arc<str>,
    pub ty: Option<TypeConstraint>,
    pub evidence: Option<EvidenceSet>,
    /// `d.f = v` 出现了几次。
    pub host_writes: i32,
    pub sole_value: Option<Arc<SemanticExpression>>,
    /// 出现了读之外的别的处理（别名 / 写进别处等）。
    pub mutated: bool,
    pub host_reads: bool,
    pub closure_reads: bool,
}

impl DisplayFieldFacts {
    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self {
            name: name.into(),
            ty: None,
            evidence: None,
            host_writes: 0,
            sole_value: None,
            mutated: false,
            host_reads: false,
            closure_reads: false,
        }
    }
}

/// 一次显示类使用（分配点 + 它的字段事实）。
#[derive(Clone, Debug)]
pub struct DisplayUse {
    pub id: i32,
    pub ty: TypeKey,
    pub allocations: i32,
    pub rejected_because: Option<Arc<str>>,
    pub fields: IndexMap<Arc<str>, DisplayFieldFacts>,
    pub delegate_sites: Vec<Arc<SemanticExpression>>,
    pub method_calls: Vec<Arc<SemanticExpression>>,
    /// `<>8__locals1` 一类别名存入。
    pub alias_stores: Vec<(i32, Arc<str>)>,
}

impl DisplayUse {
    pub fn new(id: i32, ty: TypeKey) -> Self {
        Self {
            id,
            ty,
            allocations: 0,
            rejected_because: None,
            fields: IndexMap::new(),
            delegate_sites: Vec::new(),
            method_calls: Vec::new(),
            alias_stores: Vec::new(),
        }
    }

    pub fn field(&mut self, name: &str) -> &mut DisplayFieldFacts {
        self.fields
            .entry(Arc::from(name))
            .or_insert_with(|| DisplayFieldFacts::new(name.to_string()))
    }
}

/// 标量化结果（C# `ScalarizationResult`）。
/// NOTE(port): 按 stub 只带 `method`；C# 的 `Captures` / `Locals` 在
/// 私有 `scalarize_inner` 的返回值里保留，待公共签名放开时补回记录。
#[derive(Clone, Debug)]
pub struct ScalarizationResult {
    pub method: SemanticMethod,
}

impl DisplayClassLambdaFolding {
    /// NOTE(port): stub 签名只有 `method`；完整 C# 主体见 `scalarize_inner`。
    pub fn scalarize(method: SemanticMethod) -> ScalarizationResult {
        ScalarizationResult {
            method: Self::scalarize_inner(method, None, &HashSet::new()).0,
        }
    }

    /// C# `Scalarize(method, closures, excluded)`（465–627）。返回值后两项是
    /// C# `ScalarizationResult` 的 `Captures` / `Locals`（stub 记录类型未带）。
    pub(crate) fn scalarize_inner(
        method: SemanticMethod,
        closures: Option<&dyn IClosureMethodResolver>,
        excluded: &HashSet<i32>,
    ) -> (
        SemanticMethod,
        IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        HashSet<i32>,
    ) {
        let assignments = Self::single_assignments(&method);
        let mut uses = Self::scan_display_uses(&method, excluded, &assignments);
        if uses.is_empty() {
            return (method, IndexMap::new(), HashSet::new());
        }

        let enclosing = method.method.declaring_type.clone();
        let use_ids: Vec<i32> = uses.keys().copied().collect();
        for use_id in &use_ids {
            if uses[use_id].rejected_because.is_none() {
                Self::analyze_closures(*use_id, &mut uses, closures, &enclosing, &assignments);
            }
        }

        // 别名存储的接收方必须也是被接受的显示类，否则这个显示类被存进了一个我们不展开的对象里。
        let mut changed = true;
        while changed {
            changed = false;
            for use_id in &use_ids {
                if uses[use_id].rejected_because.is_some() {
                    continue;
                }
                let stores = uses[use_id].alias_stores.clone();
                for (owner, field) in stores {
                    if uses
                        .get(&owner)
                        .is_some_and(|owner_use| owner_use.rejected_because.is_none())
                    {
                        continue;
                    }
                    let reason = format!("被存进了没有展开的显示类字段 {field}");
                    Self::reject(&mut uses[use_id], &reason);
                    changed = true;
                    break;
                }
            }
        }

        let accepted: Vec<i32> = uses
            .values()
            .filter(|item| item.rejected_because.is_none() && item.allocations > 0)
            .map(|item| item.id)
            .collect();
        for rejected in uses.values().filter(|item| item.rejected_because.is_some()) {
            Self::trace_closure(&format!(
                "显示类 #{} {} 不做标量替换：{}",
                rejected.id,
                rejected.ty.name,
                rejected.rejected_because.as_ref().unwrap()
            ));
        }

        if accepted.is_empty() {
            return (method, IndexMap::new(), HashSet::new());
        }

        let mut next_id = Self::next_scalar_local_id(&method);
        let mut parameter_names: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
        for parameter in method.parameters.iter() {
            if let SemanticExpressionKind::Parameter { index, name } = &parameter.kind
                && *index >= 0
                && !name.is_empty()
            {
                parameter_names
                    .entry(name.clone())
                    .or_insert_with(|| parameter.clone());
            }
        }
        let assigned_parameters = Self::assigned_parameters_of(&method);
        let mut defined_locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defined_locals.insert(*id);
                }
            }
        }

        let mut captures: IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>> = IndexMap::new();
        let mut locals: Vec<(i32, Arc<str>, SemanticExpression)> = Vec::new();
        for use_id in &accepted {
            let facts_list: Vec<DisplayFieldFacts> =
                uses[use_id].fields.values().cloned().collect();
            let mut map: IndexMap<Arc<str>, SemanticExpression> = IndexMap::new();
            for facts in &facts_list {
                let value: SemanticExpression;
                let aliased = facts.host_writes == 1
                    && !facts.mutated
                    && facts.sole_value.as_ref().is_some_and(|sole| {
                        matches!(&sole.kind, SemanticExpressionKind::Local { id, .. }
                        if uses.get(id).is_some_and(|target| {
                            target.alias_stores.contains(&(*use_id, facts.name.clone()))
                        }))
                    });
                if aliased {
                    value = facts.sole_value.as_ref().unwrap().as_ref().clone();
                } else if let Some(forwarded) =
                    Self::try_forwarded_value(facts, &assigned_parameters, &defined_locals)
                {
                    value = forwarded;
                } else if facts.host_writes == 0
                    && !facts.mutated
                    && parameter_names
                        .get(facts.name.as_ref())
                        .is_some_and(|named| {
                            !matches!(&named.kind, SemanticExpressionKind::Parameter { index, .. }
                            if assigned_parameters.contains(index))
                        })
                {
                    // 捕获形参的显示类字段与形参同名；外层的那句 `d.x = x` 丢了也不会读到别的值。
                    value = parameter_names[facts.name.as_ref()].clone();
                } else {
                    let ty = facts
                        .ty
                        .clone()
                        .unwrap_or_else(|| TypeConstraint::unknown(EvidenceSet::empty()));
                    let local = SemanticExpression::local(
                        next_id,
                        Some(Arc::from(
                            CompilerGeneratedNames::user_capture_name(Some(&facts.name))
                                .unwrap_or_else(|| facts.name.to_string()),
                        )),
                        ty,
                        facts.evidence.clone().unwrap_or_else(EvidenceSet::empty),
                    );
                    next_id += 1;
                    locals.push((*use_id, facts.name.clone(), local.clone()));
                    value = local;
                }

                map.insert(facts.name.clone(), value.clone());
                let normalized = CompilerGeneratedNames::normalize(&facts.name);
                if normalized != facts.name.as_ref() {
                    map.insert(Arc::from(normalized), value);
                }
            }

            if Self::trace_closure_enabled() {
                let parts: Vec<String> = facts_list
                    .iter()
                    .map(|facts| {
                        format!(
                            "{} => {} [写{}{}]",
                            facts.name,
                            SemanticDump::expression(&map[facts.name.as_ref()]),
                            facts.host_writes,
                            if facts.mutated { " 会变" } else { "" }
                        )
                    })
                    .collect();
                Self::trace_closure(&format!(
                    "显示类 #{use_id} {} 标量替换（{}）：{}",
                    uses[use_id].ty.name,
                    method.method.name,
                    parts.join("; ")
                ));
            }
            captures.insert(*use_id, map);
        }

        let fresh_locals: HashSet<i32> = locals
            .iter()
            .map(|(_, _, local)| match &local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            })
            .collect();
        let accepted_set: HashSet<i32> = accepted.iter().copied().collect();
        let rewritten = Self::rewrite_host(&method, &uses, &accepted_set, &captures, &fresh_locals);
        let rewritten = Self::initialize_unassigned_captures(rewritten, &locals, &uses);
        (rewritten, captures, accepted_set)
    }

    /// 在扫描显示类之前，对包含显示类分配且存在多次整值定义的局部运行标准 CFG（含异常边）到达定义 def-use web 拆分：
    /// 若同一寄存器局部承载了多段互不相交的生命周期（例如 Clang 复用 x22 先后分配 DisplayClass14_1 与 DisplayClass14_2），
    /// 将各不交 web 拆成独立局部 ID，使后续 SROA / FieldWrites / StripDisplayClass 都能精确独立处理。
    pub(crate) fn split_display_class_webs(method: SemanticMethod) -> SemanticMethod {
        let mut def_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut display_allocated: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *def_counts.entry(*id).or_insert(0) += 1;
                    if Self::is_display_class_allocation(&**value) {
                        display_allocated.insert(*id);
                    }
                }
            }
        }

        let candidates: HashSet<i32> = display_allocated
            .iter()
            .copied()
            .filter(|id| def_counts.get(id).copied().unwrap_or(0) >= 2)
            .collect();
        if candidates.is_empty() {
            return method;
        }

        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        // 每个定义点用 (BlockId, StmtIndex) 唯一标识，编号 0..defs.Count-1。
        let mut defs: Vec<(i32, i32, i32, TypeConstraint)> = Vec::new();
        let mut def_index_at: IndexMap<(i32, i32), usize> = IndexMap::new();
        let mut defs_by_local: IndexMap<i32, Vec<usize>> = IndexMap::new();
        for block in &method.blocks {
            for (i, stmt) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && candidates.contains(id)
                {
                    let idx = defs.len();
                    let def_type = if value.ty.is_unknown() {
                        target.ty.clone()
                    } else {
                        value.ty.clone()
                    };
                    defs.push((block.id, i as i32, *id, def_type));
                    def_index_at.insert((block.id, i as i32), idx);
                    defs_by_local.entry(*id).or_default().push(idx);
                }
            }
        }

        // 前向到达定义数据流（包含正常后继、异常后继与 jump-table IndirectBranch 目标）。
        let mut in_defs: IndexMap<i32, IndexMap<i32, HashSet<usize>>> = method
            .blocks
            .iter()
            .map(|b| (b.id, IndexMap::new()))
            .collect();
        let mut out_defs: IndexMap<i32, IndexMap<i32, HashSet<usize>>> = method
            .blocks
            .iter()
            .map(|b| (b.id, IndexMap::new()))
            .collect();
        let indirect_targets = SemanticReachability::indirect_targets(&method);
        let mut preds: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let mut succs = SemanticReachability::successors(block);
            if !indirect_targets.is_empty()
                && block
                    .statements
                    .iter()
                    .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
            {
                succs.extend(indirect_targets.iter().copied());
            }
            let mut distinct: Vec<i32> = Vec::new();
            for succ in succs {
                if !distinct.contains(&succ) {
                    distinct.push(succ);
                }
            }
            for succ in distinct {
                if blocks.contains_key(&succ) {
                    preds.entry(succ).or_default().push(block.id);
                }
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in &method.blocks {
                let mut incoming = in_defs.get(&block.id).cloned().unwrap_or_default();
                let mut in_changed = false;
                if let Some(pred_list) = preds.get(&block.id).cloned() {
                    for pred_id in pred_list {
                        let pred_out = out_defs.get(&pred_id).cloned().unwrap_or_default();
                        for (loc_id, def_set) in pred_out {
                            match incoming.get_mut(&loc_id) {
                                None => {
                                    incoming.insert(loc_id, def_set);
                                    in_changed = true;
                                }
                                Some(target_set) => {
                                    let before = target_set.len();
                                    target_set.extend(def_set);
                                    if target_set.len() != before {
                                        in_changed = true;
                                    }
                                }
                            }
                        }
                    }
                }

                let mut current = incoming.clone();
                for i in 0..block.statements.len() {
                    if let Some(def_idx) = def_index_at.get(&(block.id, i as i32)) {
                        let loc_id = defs[*def_idx].2;
                        let mut set = HashSet::new();
                        set.insert(*def_idx);
                        current.insert(loc_id, set);
                    }
                }

                let outgoing = out_defs.get(&block.id).cloned().unwrap_or_default();
                let mut out_changed = outgoing.len() != current.len();
                if !out_changed {
                    for (loc_id, def_set) in &current {
                        if outgoing.get(loc_id) != Some(def_set) {
                            out_changed = true;
                            break;
                        }
                    }
                }

                in_defs.insert(block.id, incoming);
                if out_changed || in_changed {
                    out_defs.insert(block.id, current);
                    changed |= out_changed;
                }
            }
        }

        // 并查集合并到达同一使用点的定义（包括未定义入口合并到第一个 def）。
        let mut parent: Vec<usize> = (0..defs.len()).collect();
        // 记录每个语句读某个 candidate 局部时到达该处的唯一 web（若为空则记 -1 表示入口 live-in）。
        let mut stmt_use_reaching: IndexMap<(i32, i32, i32), usize> = IndexMap::new();
        let mut has_live_in_use: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let mut current = in_defs.get(&block.id).cloned().unwrap_or_default();
            for (i, stmt) in block.statements.iter().enumerate() {
                let def_idx_here = def_index_at.get(&(block.id, i as i32)).copied();
                let def_local_here: i32 = def_idx_here.map_or(-1, |idx| defs[idx].2);

                // 收集本语句中所有对 candidate 局部的读取（整值赋值的左值目标本身不算读，只看其右值）。
                let roots: Vec<Arc<SemanticExpression>> = if let SemanticStatementKind::Assign {
                    target,
                    value,
                } = &stmt.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == def_local_here)
                {
                    vec![value.clone()]
                } else {
                    SemanticExpressionWalk::roots(stmt)
                };
                let mut used_here: HashSet<i32> = HashSet::new();
                for root in &roots {
                    for node in SemanticExpressionWalk::all(Some(root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind
                            && candidates.contains(id)
                        {
                            used_here.insert(*id);
                        }
                    }
                }

                for loc_id in used_here {
                    if let Some(reaching) = current.get(&loc_id)
                        && !reaching.is_empty()
                    {
                        let mut first: Option<usize> = None;
                        for d in reaching {
                            match first {
                                None => first = Some(*d),
                                Some(f) => union(&mut parent, f, *d),
                            }
                        }
                        let first = first.unwrap();
                        stmt_use_reaching.insert((block.id, i as i32, loc_id), first);
                    } else {
                        has_live_in_use.insert(loc_id);
                    }
                }

                if let Some(def_idx) = def_idx_here {
                    let mut set = HashSet::new();
                    set.insert(def_idx);
                    current.insert(def_local_here, set);
                }
            }
        }

        // 若同一 candidate 局部上存在相同显示类定义的多个 web（例如迭代器跨 yield 把 `d = new DC()` 存进 `this.<>8__1`
        // 后再经 `d = this.<>8__1` 读回同一个局部），它们可能指向同一个堆实例，绝不可拆成两份独立捕获变量！
        // 因此按显示类定义合并同类型 web：仅拆分不同显示类类型（如 DisplayClass14_1 vs DisplayClass14_2）
        // 或显示类与非显示类之间的真正不交寄存器复用！
        fn display_type_of(t: &TypeConstraint) -> Option<TypeKey> {
            match t {
                TypeConstraint::ManagedReference { ty: Some(rt), .. }
                    if DisplayClassLambdaFolding::is_display_class_name(Some(&rt.name)) =>
                {
                    Some(rt.clone())
                }
                TypeConstraint::ManagedValue { ty: vt, .. }
                    if DisplayClassLambdaFolding::is_display_class_name(Some(&vt.name)) =>
                {
                    Some(vt.clone())
                }
                _ => None,
            }
        }

        for (_, local_defs) in &defs_by_local {
            let mut rep_by_display_type: Vec<(TypeKey, usize)> = Vec::new();
            for d in local_defs {
                let Some(dc_type) = display_type_of(&defs[*d].3) else {
                    continue;
                };
                let mut matched = false;
                for k in 0..rep_by_display_type.len() {
                    if TypeKey::same_definition(&rep_by_display_type[k].0, &dc_type) {
                        union(&mut parent, rep_by_display_type[k].1, *d);
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    rep_by_display_type.push((dc_type, *d));
                }
            }
        }

        // 若某 candidate 局部在已结构化/块图 lambda 内部被引用，保守不拆该局部。
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                for lambda in SemanticExpressionWalk::all_statement(stmt) {
                    if let SemanticExpressionKind::Lambda {
                        graph: Some(graph), ..
                    } = &lambda.kind
                    {
                        for inner_block in &graph.blocks {
                            for inner_stmt in inner_block.statements.iter() {
                                for loc in SemanticExpressionWalk::all_statement(inner_stmt) {
                                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind
                                        && candidates.contains(id)
                                    {
                                        has_live_in_use.insert(*id);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 为拆成 2 个及以上互异类型 web 的 candidate 局部（且无入口未定义读冲突）分配新局部 ID。
        let mut next_id = Self::next_scalar_local_id(&method);
        let mut web_local_id: IndexMap<usize, (i32, TypeConstraint)> = IndexMap::new();
        let mut split_locals: HashSet<i32> = HashSet::new();
        for (loc_id, local_defs) in &defs_by_local {
            if has_live_in_use.contains(loc_id) {
                continue;
            }
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut group_roots: Vec<usize> = Vec::new();
            for d in local_defs {
                let r = find_root(&parent, *d);
                if let Some(pos) = group_roots.iter().position(|x| *x == r) {
                    groups[pos].push(*d);
                } else {
                    group_roots.push(r);
                    groups.push(vec![*d]);
                }
            }
            if groups.len() < 2 {
                continue;
            }

            split_locals.insert(*loc_id);
            // 第一组保留原 ID，其余各组分配新 ID。
            for g in 0..groups.len() {
                let rep = group_roots[g];
                let assigned_id = if g == 0 {
                    *loc_id
                } else {
                    let id = next_id;
                    next_id += 1;
                    id
                };
                let assigned_type = defs[groups[g][0]].3.clone();
                web_local_id.insert(rep, (assigned_id, assigned_type));
            }
        }

        if split_locals.is_empty() {
            return method;
        }

        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut builder: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for (i, stmt) in block.statements.iter().enumerate() {
                let is_whole_def = matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if split_locals.contains(id)))
                    && def_index_at.contains_key(&(block.id, i as i32));

                let rewrite_use = |expr: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                        && split_locals.contains(id)
                        && let Some(def_idx) = stmt_use_reaching.get(&(block.id, i as i32, *id))
                        && let Some(mapped) = web_local_id.get(&find_root(&parent, *def_idx))
                        && mapped.0 != *id
                    {
                        return Arc::new(rebuilt_local(&expr, mapped.0, mapped.1.clone()));
                    }
                    expr
                };

                let next_stmt = if is_whole_def {
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                        let mapped_val = SemanticExpressionMap::map(value.clone(), &rewrite_use);
                        let def_idx = def_index_at[&(block.id, i as i32)];
                        let mapped = web_local_id[&find_root(&parent, def_idx)].clone();
                        let mapped_target = if mapped.0
                            == match &target.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => -1,
                            } {
                            target.clone()
                        } else {
                            Arc::new(rebuilt_local(target, mapped.0, mapped.1.clone()))
                        };
                        if mapped_val.as_ref() != value.as_ref()
                            || mapped_target.as_ref() != target.as_ref()
                        {
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: mapped_target,
                                    value: mapped_val,
                                },
                                evidence: stmt.evidence.clone(),
                            }
                        } else {
                            stmt.clone()
                        }
                    } else {
                        stmt.clone()
                    }
                } else {
                    SemanticExpressionMap::map_statement(stmt, &rewrite_use)
                };

                block_changed |= next_stmt != *stmt;
                builder.push(next_stmt);
            }

            if block_changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        builder,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten_blocks.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten_blocks)
        }
    }

    pub(crate) fn next_scalar_local_id(method: &SemanticMethod) -> i32 {
        let mut next = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && *id < SemanticLocalRenumbering::NESTED_BASE
                    {
                        next = next.max(*id + 1);
                    }
                }
            }
        }
        next
    }

    /// 字段只在外层写过一次、没人再改它、值又是不会变的东西（形参、常量、<c>default</c>、从未赋值的局部），
    /// 就直接转发那个值，不另开局部。单赋值的局部不在此列：它在循环里可能每轮换一次值，而显示类实例是每轮新建、
    /// 捕获的是那一刻的值，直接转发会改变语义；这种情形开一个局部拷贝，保持写入的时机。
    fn try_forwarded_value(
        facts: &DisplayFieldFacts,
        assigned_parameters: &HashSet<i32>,
        defined_locals: &HashSet<i32>,
    ) -> Option<SemanticExpression> {
        if facts.host_writes != 1 || facts.mutated {
            return None;
        }
        let sole = facts.sole_value.as_ref()?;
        let forward = match &sole.kind {
            SemanticExpressionKind::Parameter { index, .. } => !assigned_parameters.contains(index),
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty(),
            // 从未赋值的局部是进入方法时就有的值（被折叠成 this 的那个寄存器），和形参一样不会变。
            SemanticExpressionKind::Local { id, .. } => !defined_locals.contains(id),
            _ => false,
        };
        forward.then(|| sole.as_ref().clone())
    }

    /// 显示类的构造是编译器生成的空构造，clang 内联之后只剩它体里那次 <c>object..ctor()</c>（或按相同代码折叠到别的类型上的空构造）：
    /// 分配折叠按声明类型对不上，留在分配之后。它什么也不做，不算这个实例的用处。
    pub(crate) fn drop_base_constructor_calls(method: SemanticMethod) -> SemanticMethod {
        let mut allocated: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && Self::is_display_class_allocation(value)
                {
                    allocated.insert(*id);
                }
            }
        }
        if allocated.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !(matches!(&statement.kind, SemanticStatementKind::Expression { value }
                        if matches!(&value.kind, SemanticExpressionKind::Call { method: Some(key), receiver: Some(receiver), arguments, .. }
                            if key.name.as_ref() == ".ctor" && arguments.is_empty()
                                && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if allocated.contains(id)))))
                })
                .cloned()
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

    fn scan_display_uses(
        method: &SemanticMethod,
        excluded: &HashSet<i32>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> IndexMap<i32, DisplayUse> {
        let mut uses: IndexMap<i32, DisplayUse> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::NewObject { .. })
                    && Self::is_display_class_allocation(value)
                    && !Self::is_lambda_container_allocation(value)
                {
                    let object_type = match &value.kind {
                        SemanticExpressionKind::NewObject { object_type, .. } => {
                            object_type.clone()
                        }
                        _ => unreachable!(),
                    };
                    match uses.get_mut(id) {
                        None => {
                            uses.insert(*id, DisplayUse::new(*id, object_type));
                        }
                        Some(use_) => {
                            if !TypeKey::same_definition(&use_.ty, &object_type) {
                                use_.rejected_because =
                                    Some(Arc::from("同一局部分配了不同的显示类"));
                            }
                        }
                    }
                    let use_ = uses.get_mut(id).unwrap();
                    use_.allocations += 1;
                    if excluded.contains(id) && use_.rejected_because.is_none() {
                        use_.rejected_because = Some(Arc::from("已排除"));
                    }
                }
            }
        }

        if uses.is_empty() {
            return uses;
        }

        let plumbing = Self::barrier_plumbing(method);
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if plumbing.contains(&(block.id, index as i32)) {
                    continue;
                }
                Self::scan_statement(statement, &mut uses, assignments);
            }
        }

        uses
    }

    /// GC 写屏障的簿记：预索引写回 <c>t = arm64.store_writeback(obj, off)</c> 只为给后面的
    /// <c>il2cpp.write_barrier(t, value)</c> 提供字段地址。<c>t</c> 只被写屏障读时，这些语句整组是运行期簿记，
    /// 源码里没有（字段写本身已经在别处）。显示类的字段写常带着这一对，不能因此认为显示类逃逸了。
    /// NOTE(port): C# 用引用相等 HashSet；Rust 以 (BlockId, StmtIndex) 位置集等价标记。
    fn barrier_plumbing(method: &SemanticMethod) -> HashSet<(i32, i32)> {
        let mut plumbing: HashSet<(i32, i32)> = HashSet::new();
        let mut writebacks: IndexMap<i32, (i32, i32)> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.as_ref() == "arm64.store_writeback")
                {
                    writebacks.insert(*id, (block.id, index as i32));
                }
            }
        }

        if writebacks.is_empty() {
            return plumbing;
        }

        let writeback_locations: HashSet<(i32, i32)> = writebacks.values().copied().collect();
        let mut other_readers: HashSet<i32> = HashSet::new();
        let mut barriers: Vec<((i32, i32), i32)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let location = (block.id, index as i32);
                if writeback_locations.contains(&location) {
                    continue;
                }

                let is_barrier = matches!(&statement.kind, SemanticStatementKind::Expression { value }
                        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if name.as_ref() == "il2cpp.write_barrier"
                                && matches!(&arguments.first().map(|a| &a.kind), Some(SemanticExpressionKind::Local { id, .. }) if writebacks.contains_key(id))));
                for root in SemanticExpressionWalk::roots(statement) {
                    for expression in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && writebacks.contains_key(id)
                        {
                            let first_id = match &statement.kind {
                                SemanticStatementKind::Expression { value } if is_barrier => {
                                    match &value.kind {
                                        SemanticExpressionKind::RuntimeIntrinsic {
                                            arguments,
                                            ..
                                        } => match arguments.first().map(|a| &a.kind) {
                                            Some(SemanticExpressionKind::Local { id, .. }) => {
                                                Some(*id)
                                            }
                                            _ => None,
                                        },
                                        _ => None,
                                    }
                                }
                                _ => None,
                            };
                            if is_barrier && first_id == Some(*id) {
                                barriers.push((location, *id));
                            } else {
                                other_readers.insert(*id);
                            }
                        }
                    }
                }
            }
        }

        for (id, location) in &writebacks {
            if other_readers.contains(id) {
                continue;
            }
            plumbing.insert(*location);
            for (barrier, local) in &barriers {
                if local == id {
                    plumbing.insert(*barrier);
                }
            }
        }

        plumbing
    }

    fn is_lambda_container_allocation(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::NewObject { object_type, .. }
            if LambdaContainerNames::is_container_type(Some(&object_type.name)))
    }

    fn reject(use_: &mut DisplayUse, reason: &str) {
        if use_.rejected_because.is_none() {
            use_.rejected_because = Some(Arc::from(reason));
        }
    }

    fn note_lambda_field_accesses(
        statement: &SemanticStatement,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &target.kind
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && uses.contains_key(id)
        {
            let name = key.name.clone();
            uses.get_mut(id).unwrap().field(&name).mutated = true;
            let value_owned = value.as_ref().clone();
            Self::note_lambda_field_reads(&value_owned, uses);
            return;
        }

        for root in SemanticExpressionWalk::roots(statement) {
            Self::note_lambda_field_reads(&root, uses);
        }
    }

    fn note_lambda_field_reads(
        expression: &SemanticExpression,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if uses.contains_key(id)) =>
            {
                // 建条目：只在 lambda 里出现的字段同样要有捕获局部，否则替换后 lambda 里还挂着没分配的显示类局部。
                if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                    let name = key.name.as_ref().to_string();
                    let _ = uses.get_mut(id).unwrap().field(&name);
                }
                return;
            }
            SemanticExpressionKind::Lambda { .. } => {
                for statement in expression.body_statements() {
                    Self::note_lambda_field_accesses(statement, uses);
                }
                return;
            }
            _ => {}
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::note_lambda_field_reads(&child, uses);
        }
    }

    /// 这条语句（含 lambda 体）里按引用交给调用的实参（形参是 <c>ref</c> / <c>out</c>）：被调方可以经它改写。
    pub(crate) fn by_ref_arguments(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        let mut result = Vec::new();
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } = &expression.kind
                && !parameter_types.is_empty()
            {
                for (arg, ty) in arguments.iter().zip(parameter_types.iter()) {
                    if matches!(ty, TypeConstraint::ManagedByRef { .. }) {
                        result.push(Arc::new(arg.clone()));
                    }
                }
            }
        }
        result
    }

    fn scan_statement(
        statement: &SemanticStatement,
        uses: &mut IndexMap<i32, DisplayUse>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        for handed_out in Self::by_ref_arguments(statement) {
            if let Some((use_id, name)) = Self::root_display_field(&handed_out, uses) {
                uses.get_mut(&use_id).unwrap().field(&name).mutated = true;
            }
        }

        // 取址（&d.field）或值类型成员上的实例调用（d.structField.Mutate()）同样可能原地改写该捕获字段。
        for expr in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::AddressOf { target } = &expr.kind {
                if let Some((use_id, name)) = Self::root_display_field(target, uses) {
                    uses.get_mut(&use_id).unwrap().field(&name).mutated = true;
                }
            } else if let SemanticExpressionKind::Call {
                receiver: Some(recv),
                ..
            } = &expr.kind
                && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                && !InlinedAccessorPurity::is_pure_load(&expr)
                && let Some((use_id, name)) = Self::root_display_field(recv, uses)
            {
                uses.get_mut(&use_id).unwrap().field(&name).mutated = true;
            }
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if uses.contains_key(id))
                    && matches!(&value.kind, SemanticExpressionKind::NewObject { .. })
                    && Self::is_display_class_allocation(value) =>
            {
                // 分配本身。分配实参是 ABI 残留（object_new 只有一个参数），照常扫，里面若有显示类局部就算逃逸。
                if let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind {
                    for argument in arguments.iter() {
                        Self::scan_expression(argument, uses, assignments, None, Some(statement));
                    }
                }
            }
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if uses.contains_key(id)) =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    let use_ = uses.get_mut(id).unwrap();
                    Self::reject(use_, "局部还被赋了分配以外的值");
                }
                let value_owned = value.as_ref().clone();
                Self::scan_expression(&value_owned, uses, assignments, None, Some(statement));
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), is_static: false }
                    if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if uses.contains_key(id))) =>
            {
                let (owner_id, field_name) = match &target.kind {
                    SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } => match &receiver.kind {
                        SemanticExpressionKind::Local { id, .. } => (*id, key.name.clone()),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                let target_owned = target.as_ref().clone();
                {
                    let use_ = uses.get_mut(&owner_id).unwrap();
                    let facts = use_.field(&field_name);
                    facts.host_writes += 1;
                    facts.sole_value = Some(value.clone());
                    Self::note_type(facts, &target_owned);
                }
                if let SemanticExpressionKind::Local { id, .. } = &value.kind
                    && uses.contains_key(id)
                {
                    let stored_id = *id;
                    uses.get_mut(&stored_id)
                        .unwrap()
                        .alias_stores
                        .push((owner_id, field_name));
                    return;
                }
                let value_owned = value.as_ref().clone();
                Self::scan_expression(&value_owned, uses, assignments, None, Some(statement));
            }
            SemanticStatementKind::Assign { target, value } => {
                Self::scan_target(target, uses, assignments, statement);
                Self::scan_expression(value, uses, assignments, Some(target), Some(statement));
            }
            _ => {
                for root in SemanticExpressionWalk::roots(statement) {
                    let parent = SemanticExpression::new(
                        SemanticExpressionKind::Unknown {
                            reason: Arc::from(SemanticDump::statement(statement)),
                            address: None,
                        },
                        root.ty.clone(),
                        root.evidence.clone(),
                    );
                    Self::scan_expression(&root, uses, assignments, Some(&parent), Some(statement));
                }
            }
        }
    }

    pub(crate) fn root_parameter(expression: &SemanticExpression) -> Option<i32> {
        let mut current = expression;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            current = receiver;
        }
        match &current.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            _ => None,
        }
    }

    fn root_display_field(
        expression: &SemanticExpression,
        uses: &IndexMap<i32, DisplayUse>,
    ) -> Option<(i32, Arc<str>)> {
        let mut current = expression;
        while let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &current.kind
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && uses.contains_key(id)
            {
                return Some((*id, key.name.clone()));
            }
            current = receiver;
        }
        None
    }

    fn note_type(facts: &mut DisplayFieldFacts, field: &SemanticExpression) {
        if facts.ty.as_ref().is_none_or(|ty| ty.is_unknown()) && !field.ty.is_unknown() {
            facts.ty = Some(field.ty.clone());
            facts.evidence = Some(field.evidence.clone());
        }
    }

    /// 赋值目标：根在显示类字段上的子字段写（<c>d.ray.m_Direction.y = v</c>）让该字段变成「会变」。
    fn scan_target(
        target: &SemanticExpression,
        uses: &mut IndexMap<i32, DisplayUse>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        scanning: &SemanticStatement,
    ) {
        let mut current = target;
        while let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &current.kind
        {
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && uses.contains_key(id)
            {
                let use_id = *id;
                let field_name = key.name.clone();
                let current_owned = current.clone();
                let facts = uses.get_mut(&use_id).unwrap().field(&field_name);
                Self::note_type(facts, &current_owned);
                // 写进引用类型字段所指对象的成员，字段本身（那个引用）没变；值类型字段才是被改写。
                if Self::is_reference_typed(&current_owned) {
                    facts.host_reads = true;
                } else {
                    facts.mutated = true;
                }
                return;
            }
            current = receiver;
        }

        Self::scan_expression(target, uses, assignments, None, Some(scanning));
    }

    fn scan_expression(
        expression: &SemanticExpression,
        uses: &mut IndexMap<i32, DisplayUse>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        _parent: Option<&SemanticExpression>,
        scanning: Option<&SemanticStatement>,
    ) {
        // Local 被当成值使用。
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && uses.contains_key(id)
        {
            let reason = format!(
                "显示类实例被当成值使用（传参、比较、返回或存进别处）：{}",
                scanning.map(SemanticDump::statement).unwrap_or_default()
            );
            let use_ = uses.get_mut(id).unwrap();
            Self::reject(use_, &reason);
            return;
        }
        // Field 读写（接收者是显示类局部）。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && uses.contains_key(id)
        {
            let use_id = *id;
            let field_name = key.name.clone();
            let facts = uses.get_mut(&use_id).unwrap().field(&field_name);
            facts.host_reads = true;
            Self::note_type(facts, expression);
            return;
        }
        // 委托构造点。
        if let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind
            && arguments.len() >= 2
            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if uses.contains_key(id))
            && let Some(target_id) = match &arguments[0].kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }
            && let Some(usage) = Self::try_usage_name(&arguments[1], assignments)
            && let Some(usage_type) = Self::try_parse_method_usage_type(&usage)
            && TypeKey::same_definition(&usage_type, &uses[&target_id].ty)
        {
            uses.get_mut(&target_id)
                .unwrap()
                .delegate_sites
                .push(Arc::new(expression.clone()));
            for argument in arguments.iter().skip(1) {
                Self::scan_expression(argument, uses, assignments, None, scanning);
            }
            return;
        }
        // 对自己方法的调用。
        if let SemanticExpressionKind::Call {
            method: Some(key),
            receiver: Some(receiver),
            arguments,
            ..
        } = &expression.kind
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && uses.contains_key(id)
            && TypeKey::same_definition(&key.declaring_type, &uses[id].ty)
        {
            let target_id = *id;
            uses.get_mut(&target_id)
                .unwrap()
                .method_calls
                .push(Arc::new(expression.clone()));
            for argument in arguments.iter() {
                Self::scan_expression(argument, uses, assignments, None, scanning);
            }
            return;
        }
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            // 已经折好的 lambda 体经字段读写这个显示类（内层显示类先展开、它指向外层的 CS$<>8__locals 链并回外层局部之后，
            // colordots GameUI.OnNextClickRoutine 的 `d0.reachedIndex++; d0.reached = true`）：与闭包方法体里的 this.f 同账，
            // 标量替换时一并换成同一个局部（C# 的 lambda 按引用共享捕获变量）。别的出现（当成值传出去）不展开。
            for statement in expression.body_statements() {
                Self::note_lambda_field_accesses(statement, uses);
            }
            return;
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::scan_expression(&child, uses, assignments, Some(expression), scanning);
        }
    }

    // ---- 闭包体：this 只许当字段接收者 --------------------------------------------------------------

    fn analyze_closures(
        use_id: i32,
        uses: &mut IndexMap<i32, DisplayUse>,
        closures: Option<&dyn IClosureMethodResolver>,
        enclosing: &TypeKey,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let mut usages: Vec<String> = Vec::new();
        let delegate_sites = uses[&use_id].delegate_sites.clone();
        for site in &delegate_sites {
            let usage = match &site.kind {
                SemanticExpressionKind::NewObject { arguments, .. } if arguments.len() >= 2 => {
                    Self::try_usage_name(&arguments[1], assignments)
                }
                _ => None,
            };
            match usage {
                Some(usage) => usages.push(usage),
                None => {
                    let use_ = uses.get_mut(&use_id).unwrap();
                    Self::reject(use_, "委托构造没有方法 usage");
                    return;
                }
            }
        }

        let method_calls = uses[&use_id].method_calls.clone();
        for call in &method_calls {
            if let SemanticExpressionKind::Call {
                method: Some(key), ..
            } = &call.kind
            {
                usages.push(Self::method_usage(key));
            }
        }

        // aliasFieldsByOwner：owner -> field -> 唯一目标显示类 id。
        let mut alias_entries: Vec<(i32, Arc<str>, i32)> = Vec::new();
        for other in uses.values() {
            for (owner, field) in &other.alias_stores {
                alias_entries.push((*owner, field.clone(), other.id));
            }
        }
        let mut by_owner: IndexMap<i32, Vec<(Arc<str>, i32)>> = IndexMap::new();
        for (owner, field, target) in alias_entries {
            by_owner.entry(owner).or_default().push((field, target));
        }
        let mut alias_fields_by_owner: IndexMap<i32, IndexMap<Arc<str>, i32>> = IndexMap::new();
        for (owner, pairs) in by_owner {
            let mut by_field: IndexMap<Arc<str>, Vec<i32>> = IndexMap::new();
            for (field, target) in pairs {
                by_field.entry(field).or_default().push(target);
            }
            let mut owner_map: IndexMap<Arc<str>, i32> = IndexMap::new();
            for (field, targets) in by_field {
                let mut distinct: Vec<i32> = Vec::new();
                for t in &targets {
                    if !distinct.contains(t) {
                        distinct.push(*t);
                    }
                }
                if distinct.len() == 1 {
                    owner_map.insert(field, targets[0]);
                }
            }
            alias_fields_by_owner.insert(owner, owner_map);
        }

        let mut distinct_usages: Vec<String> = Vec::new();
        for usage in usages {
            if !distinct_usages.contains(&usage) {
                distinct_usages.push(usage);
            }
        }
        for usage in &distinct_usages {
            let closure = closures.and_then(|c| c.resolve_closure(usage, enclosing));
            let Some(closure) = closure else {
                let reason = format!("闭包体解析不出来：{usage}");
                let use_ = uses.get_mut(&use_id).unwrap();
                Self::reject(use_, &reason);
                return;
            };
            let statements: Vec<SemanticStatement> = closure
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .cloned()
                .collect();
            if let Err(reason) = Self::visit_closure_statements(
                use_id,
                statements.iter(),
                &alias_fields_by_owner,
                uses,
            ) {
                let reject_reason = format!("闭包体 {} 不满足：{reason}", closure.method.name);
                let use_ = uses.get_mut(&use_id).unwrap();
                Self::reject(use_, &reject_reason);
                return;
            }
        }
    }

    /// <summary>
    /// 闭包体里的显示类 <c>this</c>（含已折进体里的嵌套 lambda 的体）只许当字段接收者；
    /// 顺便记下闭包体读 / 写了哪些字段（含 2+ 层嵌套 <c>CS$&lt;&gt;8__locals</c>、取址 <c>AddressOf</c> 与结构体接收者变异调用）。
    /// </summary>
    fn visit_closure_statements<'a>(
        use_id: i32,
        statements: impl IntoIterator<Item = &'a SemanticStatement>,
        alias_fields_by_owner: &IndexMap<i32, IndexMap<Arc<str>, i32>>,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) -> Result<(), String> {
        for statement in statements {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                let target_owned = target.as_ref().clone();
                Self::mark_closure_write(use_id, &target_owned, alias_fields_by_owner, uses);
            }

            for handed_out in Self::by_ref_arguments(statement) {
                Self::mark_closure_write(use_id, &handed_out, alias_fields_by_owner, uses);
            }

            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::AddressOf { target } = &expr.kind {
                    Self::mark_closure_write(use_id, target, alias_fields_by_owner, uses);
                } else if let SemanticExpressionKind::Call {
                    receiver: Some(recv),
                    ..
                } = &expr.kind
                    && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                {
                    Self::mark_closure_write(use_id, recv, alias_fields_by_owner, uses);
                }
            }

            for root in SemanticExpressionWalk::roots(statement) {
                if let Err(mut reason) =
                    Self::visit_closure_expression(use_id, &root, alias_fields_by_owner, uses)
                {
                    if Self::trace_closure_enabled() {
                        reason += &format!("，于 {}", SemanticDump::statement(statement));
                    }
                    return Err(reason);
                }
            }
        }

        Ok(())
    }

    fn mark_closure_write(
        use_id: i32,
        target: &SemanticExpression,
        alias_fields_by_owner: &IndexMap<i32, IndexMap<Arc<str>, i32>>,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) {
        let mut chain: Vec<&SemanticExpression> = Vec::new();
        let mut current = target;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            chain.push(current);
            current = receiver;
        }

        if !matches!(
            &current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) || chain.is_empty()
        {
            return;
        }

        // 用 while 逐层剥离任意深度的 CS$<>8__locals 别名链（2 层、3 层及更深嵌套显示类），
        // 同时递减剩余链深度 top，确保 `this.CS$<>8__locals1.refObj = newObj`（剥离后 top == 0）准确置 Mutated = true！
        let mut owner = use_id;
        let mut top = chain.len() - 1;
        while top >= 1 {
            let field_name = match &chain[top].kind {
                SemanticExpressionKind::Field { key, .. } => key.name.clone(),
                _ => unreachable!(),
            };
            let Some(aliased) = alias_fields_by_owner
                .get(&owner)
                .and_then(|m| m.get(field_name.as_ref()))
                .copied()
            else {
                break;
            };
            uses.get_mut(&owner)
                .unwrap()
                .field(&field_name)
                .closure_reads = true;
            owner = aliased;
            top -= 1;
        }

        let first = chain[top];
        let first_name = match &first.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.clone(),
            _ => unreachable!(),
        };
        let facts = uses.get_mut(&owner).unwrap().field(&first_name);
        Self::note_type(facts, first);
        // 剥离完所有显示类别名后，若还有更内层成员（top >= 1）且 first 是引用类型字段，则写的是所指对象的成员而非字段本身。
        if top >= 1 && Self::is_reference_typed(first) {
            facts.closure_reads = true;
        } else {
            facts.mutated = true;
        }
    }

    fn is_reference_typed(field: &SemanticExpression) -> bool {
        matches!(field.ty, TypeConstraint::ManagedReference { .. })
    }

    fn visit_closure_expression(
        use_id: i32,
        expression: &SemanticExpression,
        alias_fields_by_owner: &IndexMap<i32, IndexMap<Arc<str>, i32>>,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) -> Result<(), String> {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index: -1, .. } => {
                return Err("this 被当成值使用".to_string());
            }
            SemanticExpressionKind::Field {
                is_static: false, ..
            } if Self::try_visit_display_field_chain(
                use_id,
                expression,
                alias_fields_by_owner,
                uses,
            ) =>
            {
                return Ok(());
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } if matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) =>
            {
                // 对自己方法的调用（递归的局部函数）：参数照常查，this 作接收者可以。
                for argument in arguments.iter() {
                    Self::visit_closure_expression(use_id, argument, alias_fields_by_owner, uses)?;
                }
                return Ok(());
            }
            SemanticExpressionKind::Lambda { .. } => {
                return Self::visit_closure_statements(
                    use_id,
                    expression.body_statements(),
                    alias_fields_by_owner,
                    uses,
                );
            }
            _ => {}
        }

        for child in SemanticExpressionWalk::children(expression) {
            Self::visit_closure_expression(use_id, &child, alias_fields_by_owner, uses)?;
        }

        Ok(())
    }

    fn try_visit_display_field_chain(
        start_owner: i32,
        outermost: &SemanticExpression,
        alias_map: &IndexMap<i32, IndexMap<Arc<str>, i32>>,
        uses: &mut IndexMap<i32, DisplayUse>,
    ) -> bool {
        let mut chain: Vec<&SemanticExpression> = Vec::new();
        let mut current = outermost;
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &current.kind
        {
            chain.push(current);
            current = receiver;
        }

        if !matches!(
            &current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) || chain.is_empty()
        {
            return false;
        }

        let mut owner = start_owner;
        let mut top = chain.len() - 1;
        while top >= 1 {
            let field_name = match &chain[top].kind {
                SemanticExpressionKind::Field { key, .. } => key.name.clone(),
                _ => unreachable!(),
            };
            let Some(aliased) = alias_map
                .get(&owner)
                .and_then(|m| m.get(field_name.as_ref()))
                .copied()
            else {
                break;
            };
            uses.get_mut(&owner)
                .unwrap()
                .field(&field_name)
                .closure_reads = true;
            owner = aliased;
            top -= 1;
        }

        let leaf_field = chain[top];
        let leaf_name = match &leaf_field.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.clone(),
            _ => unreachable!(),
        };
        let facts = uses.get_mut(&owner).unwrap().field(&leaf_name);
        facts.closure_reads = true;
        Self::note_type(facts, leaf_field);
        true
    }

    // ---- 改写外层方法 --------------------------------------------------------------------------------

    fn rewrite_host(
        method: &SemanticMethod,
        _uses: &IndexMap<i32, DisplayUse>,
        accepted: &HashSet<i32>,
        captures: &IndexMap<i32, IndexMap<Arc<str>, SemanticExpression>>,
        fresh_locals: &HashSet<i32>,
    ) -> SemanticMethod {
        let replace_reads = |expression: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } = &expression.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && accepted.contains(id)
                && let Some(value) = captures.get(id).and_then(|m| m.get(key.name.as_ref()))
            {
                return Arc::new(value.clone());
            }
            expression
        };

        let plumbing = Self::barrier_plumbing(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if plumbing.contains(&(block.id, index as i32))
                    && SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if accepted.contains(id))
                    })
                {
                    changed = true;
                    continue;
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                    } = &target.kind
                    && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    && accepted.contains(id)
                {
                    changed = true;
                    // 新开的局部：这句写入变成对它的赋值。别名存储 / 转发的字段：信息已经在捕获表里，语句删掉。
                    let captured = captures[id].get(key.name.as_ref()).cloned();
                    if let Some(captured) = captured
                        && matches!(&captured.kind, SemanticExpressionKind::Local { id: target_id, .. } if fresh_locals.contains(target_id))
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(captured),
                                value: SemanticExpressionMap::map(value.clone(), &replace_reads),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    continue;
                }

                let next = SemanticExpressionMap::map_statement(statement, &replace_reads);
                changed |= next != *statement;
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    /// <summary>
    /// 显示类分配时字段都是零值。被读（外层或 lambda）之前不是每条路径都写过的捕获变量，
    /// 在分配处补一句 <c>V = default</c>，保持「新建实例字段为零」的语义，也免得 C# 报使用未赋值的局部。
    /// </summary>
    fn initialize_unassigned_captures(
        method: SemanticMethod,
        locals: &[(i32, Arc<str>, SemanticExpression)],
        uses: &IndexMap<i32, DisplayUse>,
    ) -> SemanticMethod {
        if locals.is_empty() {
            return method;
        }

        let tracked: IndexSet<i32> = locals
            .iter()
            .map(|(_, _, local)| match &local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            })
            .collect();
        let mut by_use: IndexMap<i32, Vec<(i32, Arc<str>, SemanticExpression)>> = IndexMap::new();
        for item in locals {
            by_use.entry(item.0).or_default().push(item.clone());
        }
        // 委托构造点等于读它的闭包体用到的所有捕获变量。
        fn reads_for(
            expression: &SemanticExpression,
            by_use: &IndexMap<i32, Vec<(i32, Arc<str>, SemanticExpression)>>,
            uses: &IndexMap<i32, DisplayUse>,
            site: bool,
        ) -> Vec<i32> {
            let target_id = if site {
                if let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind
                    && !arguments.is_empty()
                {
                    match &arguments[0].kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    }
                } else {
                    None
                }
            } else if let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } = &expression.kind
            {
                match &receiver.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }
            } else {
                None
            };
            let Some(target_id) = target_id else {
                return Vec::new();
            };
            let Some(owned) = by_use.get(&target_id) else {
                return Vec::new();
            };
            owned
                .iter()
                .filter(|item| {
                    uses[&target_id]
                        .fields
                        .get(item.1.as_ref())
                        .is_some_and(|facts| facts.closure_reads || facts.mutated)
                })
                .map(|item| match &item.2.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => -1,
                })
                .collect()
        }

        // 局部函数 / b__ 的直接调用同理。
        let unassigned = {
            let virtual_reads = |expression: &SemanticExpression| -> Vec<i32> {
                let mut result = reads_for(expression, &by_use, uses, true);
                result.extend(reads_for(expression, &by_use, uses, false));
                result
            };
            DefiniteAssignment::unassigned_reads(&method, &tracked, Some(&virtual_reads))
        };

        // 若显示类分配在循环外、而其闭包站点（委托创建 / 直接调用）位于不包含该分配块的循环内
        // （如 `int x; for (int i = 0; i < 3; i++) { x = i; list.Add(() => x); }`），
        // 必须在分配处插入 `V = Uninitialized()` 作用域锚点，防止后续 LocalScopeNormalizer 将外层共享捕获下沉进循环体
        // 变成 C# 5+ 每轮独立捕获语义（0, 1, 2 代替 2, 2, 2）！
        let loop_outer_anchors = Self::find_loop_outer_captured_locals(&method, &by_use, uses);

        if unassigned.is_empty() && loop_outer_anchors.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                statements.push(statement.clone());
                let Some(target_id) = (match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && Self::is_display_class_allocation(value) =>
                    {
                        match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => Some(*id),
                            _ => None,
                        }
                    }
                    _ => None,
                }) else {
                    continue;
                };
                let Some(owned) = by_use.get(&target_id).cloned() else {
                    continue;
                };

                for item in &owned {
                    let local_id = match &item.2.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    if unassigned.contains(&local_id) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(item.2.clone()),
                                value: default_intrinsic(
                                    "Default",
                                    item.2.ty.clone(),
                                    &statement.evidence,
                                ),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                    } else if loop_outer_anchors.contains(&local_id) {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(item.2.clone()),
                                value: default_intrinsic(
                                    "Uninitialized",
                                    item.2.ty.clone(),
                                    &statement.evidence,
                                ),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                    }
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

    /// <summary>
    /// 找出分配点在循环外、但捕获该局部的闭包站点位于不包含分配点的循环中的标量化局部 ID。
    /// </summary>
    fn find_loop_outer_captured_locals(
        method: &SemanticMethod,
        by_use: &IndexMap<i32, Vec<(i32, Arc<str>, SemanticExpression)>>,
        uses: &IndexMap<i32, DisplayUse>,
    ) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        if by_use.is_empty() {
            return result;
        }

        let mut alloc_blocks: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        let mut site_blocks: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && by_use.contains_key(id)
                    && Self::is_display_class_allocation(value)
                {
                    alloc_blocks.entry(*id).or_default().insert(block.id);
                }

                for expr in SemanticExpressionWalk::all_statement(stmt) {
                    if let SemanticExpressionKind::NewObject { arguments, .. } = &expr.kind
                        && !arguments.is_empty()
                        && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if by_use.contains_key(id))
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                            site_blocks.entry(*id).or_default().insert(block.id);
                        }
                    } else if let SemanticExpressionKind::Call {
                        receiver: Some(receiver),
                        ..
                    } = &expr.kind
                        && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if by_use.contains_key(id))
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                            site_blocks.entry(*id).or_default().insert(block.id);
                        }
                    }
                }
            }
        }

        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        for (use_id, owned) in by_use {
            let (Some(allocs), Some(sites)) = (alloc_blocks.get(use_id), site_blocks.get(use_id))
            else {
                continue;
            };

            let mut has_loop_nested_site = false;
            for site_block in sites {
                if allocs.contains(site_block) {
                    continue;
                }

                // 检查 siteBlock 能否不经 allocs 里的任何块沿 >= 1 条边回到自身（说明 siteBlock 在外层分配点之外的某个循环里）。
                if can_reach_self_avoiding(*site_block, allocs, &blocks) {
                    has_loop_nested_site = true;
                    break;
                }
            }

            if !has_loop_nested_site {
                continue;
            }

            for item in owned {
                if let Some(facts) = uses[use_id].fields.get(item.1.as_ref())
                    && (facts.closure_reads || facts.mutated)
                {
                    if let SemanticExpressionKind::Local { id, .. } = &item.2.kind {
                        result.insert(*id);
                    }
                }
            }
        }

        result
    }

    /// C# Scalarize / StructClosures 两处重复的「形参是否被改写过」扫描
    /// （Scalarize.cs 521–560 与 StructClosures.cs 151–189 同文）。
    pub(crate) fn assigned_parameters_of(method: &SemanticMethod) -> HashSet<i32> {
        let mut assigned_parameters: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(mutated) = Self::root_parameter(target)
                {
                    assigned_parameters.insert(mutated);
                }

                for by_ref_arg in Self::by_ref_arguments(statement) {
                    if let Some(by_ref_param) = Self::root_parameter(&by_ref_arg) {
                        assigned_parameters.insert(by_ref_param);
                    }
                }

                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::AddressOf { target } = &expr.kind {
                        if let Some(addr_param) = Self::root_parameter(target) {
                            assigned_parameters.insert(addr_param);
                        }
                    } else if let SemanticExpressionKind::Call {
                        receiver: Some(recv),
                        ..
                    } = &expr.kind
                        && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                        && let Some(struct_param) = Self::root_parameter(recv)
                    {
                        assigned_parameters.insert(struct_param);
                    }
                }
            }
        }

        // ECMA-334 §12.21.5.1 (CS1628)：ref / out / in 形参不能被 lambda / 局部函数直接捕获，必须保留局部快照。
        for parameter in method.parameters.iter() {
            if matches!(parameter.ty, TypeConstraint::ManagedByRef { .. })
                && let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind
            {
                assigned_parameters.insert(*index);
            }
        }
        assigned_parameters
    }

    // ---- central-file 小助手（NOTE(port)，见文件头）----------------------------------------------------

    /// C# `SingleAssignments`（central 5020–5036）。
    pub(crate) fn single_assignments(
        method: &SemanticMethod,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *counts.entry(*id).or_insert(0) += 1;
                    values.insert(*id, value.clone());
                }
            }
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1)
            .collect()
    }

    /// C# `IsDisplayClassAllocation`（central 2464–2466）。
    pub(crate) fn is_display_class_allocation(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::NewObject { object_type, .. }
            if Self::is_display_class_name(Some(&object_type.name)))
    }

    /// C# `MethodUsage(MethodKey)` / `MethodUsage(TypeKey, string)`（central 2372–2384）。
    pub(crate) fn method_usage(method: &MethodKey) -> String {
        Self::method_usage_of(&method.declaring_type, &method.name)
    }

    pub(crate) fn method_usage_of(ty: &TypeKey, method_name: &str) -> String {
        let assembly = ty.assembly.as_ref();
        let full_name = if ty.namespace.is_empty() {
            ty.name.to_string()
        } else {
            format!("{}.{}", ty.namespace, ty.name)
        };
        if assembly.is_empty() {
            format!("metadata.method::{full_name}::{method_name}")
        } else {
            format!("metadata.method:{assembly}:{full_name}::{method_name}")
        }
    }

    /// C# `TryParseMethodUsageType`（central 2643–2693）。
    pub(crate) fn try_parse_method_usage_type(usage: &str) -> Option<TypeKey> {
        const PREFIX: &str = "metadata.method:";
        let rest = usage.strip_prefix(PREFIX)?;
        let split = rest.find("::")?;
        let owner = &rest[..split];
        let (assembly, full_name) = match owner.find(':') {
            Some(colon) => (&owner[..colon], &owner[colon + 1..]),
            None => ("", owner),
        };
        if full_name.is_empty() {
            return None;
        }

        // 泛型实参表里的点号（`<>c__2<System.Object>`）不是命名空间分隔。
        let mut dot: Option<usize> = None;
        let mut depth: i32 = 0;
        let bytes = full_name.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'<' if index + 1 < bytes.len() && bytes[index + 1] == b'>' => {
                    index += 1;
                }
                b'<' => depth += 1,
                b'>' => depth = (depth - 1).max(0),
                b'.' if depth == 0 => {
                    dot = Some(index);
                }
                _ => {}
            }
            index += 1;
        }

        Some(match dot {
            Some(d) => TypeKey::new(assembly, &full_name[..d], &full_name[d + 1..]),
            None => TypeKey::new(assembly, "", full_name),
        })
    }

    /// C# `TryUsageName`（central 3041–3127）。
    pub(crate) fn try_usage_name(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<String> {
        let mut visiting: HashSet<i32> = HashSet::new();
        Self::try_usage_name_inner(expression, assignments, &mut visiting)
    }

    fn try_usage_name_inner(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
        visiting: &mut HashSet<i32>,
    ) -> Option<String> {
        let mut current_owned: SemanticExpression = expression.clone();
        for _ in 0..8 {
            let current = &current_owned;
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = assignments.get(id) else {
                        return None;
                    };
                    if !visiting.insert(*id) {
                        return None;
                    }
                    current_owned = definition.as_ref().clone();
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("metadata.method:") =>
                {
                    return Some(name.to_string());
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.unknown" && !arguments.is_empty() => {
                    current_owned = arguments[0].clone();
                    continue;
                }
                SemanticExpressionKind::Constant { value, .. } => {
                    return match value {
                        ConstValue::Str(text) if text.contains("metadata.method:") => {
                            Some(text.to_string())
                        }
                        _ => None,
                    };
                }
                SemanticExpressionKind::Field { key, .. }
                    if CompilerGeneratedNames::is_closure_method_name(Some(&key.name)) =>
                {
                    return Some(Self::method_usage_of(&key.declaring_type, &key.name));
                }
                SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } if CompilerGeneratedNames::is_closure_method_name(Some(&method.name)) => {
                    return Some(Self::method_usage(method));
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && let Some(usage) =
                            Self::try_usage_name_inner(receiver, assignments, visiting)
                    {
                        return Some(usage);
                    }
                    for argument in arguments.iter() {
                        if let Some(usage) =
                            Self::try_usage_name_inner(argument, assignments, visiting)
                        {
                            return Some(usage);
                        }
                    }
                    return None;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "call.unknown" | "call.indirect")
                    && !arguments.is_empty() =>
                {
                    for argument in arguments.iter() {
                        if let Some(usage) =
                            Self::try_usage_name_inner(argument, assignments, visiting)
                        {
                            return Some(usage);
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// C# `IsThis`（central 3670–3671）。
    pub(crate) fn is_this(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        )
    }

    /// C# `TryCapture`（central 3531–3553）。
    pub(crate) fn try_capture(
        fields: &IndexMap<Arc<str>, SemanticExpression>,
        name: &str,
    ) -> Option<SemanticExpression> {
        if let Some(value) = fields.get(name) {
            return Some(value.clone());
        }
        let normalized = CompilerGeneratedNames::normalize(name);
        if let Some(value) = fields.get(normalized.as_str()) {
            return Some(value.clone());
        }
        for (key, value) in fields {
            if CompilerGeneratedNames::same(key, name) {
                return Some(value.clone());
            }
        }
        None
    }

    /// C# `IsLocalFunctionDeclaration`（central 467–481）。
    pub(crate) fn is_local_function_declaration(statement: &SemanticStatement) -> Option<String> {
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            && matches!(
                &arguments.first().map(|a| &a.kind),
                Some(SemanticExpressionKind::Lambda { .. })
            )
            && arguments.len() == 1
            && let Some(suffix) = name.strip_prefix("local.function:")
        {
            return Some(suffix.to_string());
        }
        None
    }

    /// C# `s_traceClosure`（central 2218–2219）。
    pub(crate) fn trace_closure_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_CLOSURE") == Some("1")
    }

    /// C# `TraceClosure`（central 2221–2228）。
    pub(crate) fn trace_closure(message: &str) {
        if Self::trace_closure_enabled() {
            eprintln!("[closure] {message}");
        }
    }
}

fn rebuilt_local(
    expression: &SemanticExpression,
    id: i32,
    ty: TypeConstraint,
) -> SemanticExpression {
    match &expression.kind {
        SemanticExpressionKind::Local {
            preferred_name,
            ssa_identity,
            ..
        } => SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id,
                preferred_name: preferred_name.clone(),
                ssa_identity: *ssa_identity,
            },
            ty,
            evidence: expression.evidence.clone(),
        },
        _ => expression.clone(),
    }
}

/// C# `new SemanticExpression.RuntimeIntrinsic("Default", [], ty, evidence)`。
fn default_intrinsic(
    name: &str,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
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
        ty,
        evidence: evidence.clone(),
    })
}

fn find_root(parent: &[usize], mut x: usize) -> usize {
    while parent[x] != x {
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

fn can_reach_self_avoiding(
    start: i32,
    avoid: &HashSet<i32>,
    block_map: &IndexMap<i32, SemanticBlock>,
) -> bool {
    let Some(start_block) = block_map.get(&start) else {
        return false;
    };

    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = Vec::new();
    for succ in SemanticReachability::successors(start_block) {
        if !avoid.contains(&succ) {
            pending.push(succ);
        }
    }

    while let Some(id) = pending.pop() {
        if id == start {
            return true;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(blk) = block_map.get(&id) else {
            continue;
        };
        for succ in SemanticReachability::successors(blk) {
            if !avoid.contains(&succ) {
                pending.push(succ);
            }
        }
    }

    false
}
