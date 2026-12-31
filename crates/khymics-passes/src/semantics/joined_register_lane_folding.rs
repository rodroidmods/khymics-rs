//! Port of `Khymics.Decompiler/Semantics/JoinedRegisterLaneFolding.cs`.
//!
//! 汇合点上两格寄存器的值类型：`insert.register_lane(insert.register_lane(Default(T), 0, a), 1, b)` 的 a、b 是各条来路上分别赋值的
//! 寄存器局部。每条来路上 a、b 都是同一颗 T 值 V 的第 0、1 格时，从那条来路来的就是 V：在每个赋值块里补一句 `w = V`，用处换成 w。
//! 一条来路上的两格也可以不是哪颗现成的值，而是就地按字段拼出来的一颗：那条来路上补的是 `w = default; w.a = …; w.b = …`。
//!
//! NOTE(port): cross-family helpers `RegisterValueConstructionFolding::whole_of_lane_pair`
//! and `RegisterLaneReturnFieldFolding::construct_from_lanes` have since landed
//! with full bodies, so the same-block and cross-block plans below are live.
//! `SemanticLoweringSession.IsSpanLike`
//! maps to `lookup.is_by_ref_like(type) != Some(true)` (see report).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::hfa_return_use_folding::HfaReturnUseFolding;
use super::register_lane_return_field_folding::RegisterLaneReturnFieldFolding;
use super::register_lanes::{INSERT, LANE_BYTES};
use super::register_value_construction_folding::RegisterValueConstructionFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

/// C# `record JoinedRegisterLaneFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct JoinedRegisterLaneFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

struct Site {
    block: i32,
    index: usize,
    value: Arc<SemanticExpression>,
}

struct PlanState<'a> {
    assigned: &'a HashMap<i32, Vec<Site>>,
    uses: &'a HashMap<(i32, i32), Vec<(i32, usize)>>,
    by_ref: &'a IndexSet<i32>,
    blocks: &'a HashMap<i32, &'a SemanticBlock>,
    predecessors: Option<IndexMap<i32, Arc<[i32]>>>,
    definitions: Option<IndexMap<i32, Arc<SemanticExpression>>>,
    method: &'a SemanticMethod,
    lookup: &'a dyn IInstanceFieldLookup,
    abi: Option<&'a dyn AbiLayoutClassifier>,
    context: &'a TypeKey,
    additions: HashMap<i32, Vec<(usize, SemanticStatement)>>,
    next_local: i32,
}

impl PlanState<'_> {
    fn predecessors(&mut self) -> &IndexMap<i32, Arc<[i32]>> {
        self.predecessors
            .get_or_insert_with(|| HfaReturnUseFolding::predecessors(self.method))
    }

    fn definitions(&mut self) -> &IndexMap<i32, Arc<SemanticExpression>> {
        self.definitions
            .get_or_insert_with(|| SemanticDefinitions::collect(self.method))
    }

    /// from 顺着直线段走得到 to：每一步都是无条件跳、落点只有这一个前驱。
    fn straight_to(&mut self, from: i32, to: i32) -> bool {
        let mut current = from;
        for _steps in 0..8 {
            let Some(block) = self.blocks.get(&current) else {
                return false;
            };
            let Some(last) = block.statements.last() else {
                return false;
            };
            let SemanticStatementKind::Branch { target_block: next } = &last.kind else {
                return false;
            };
            if !self.blocks.contains_key(next) || *next == from {
                return false;
            }
            let preds = self.predecessors().get(next).cloned().unwrap_or_default();
            if preds.len() != 1 {
                return false;
            }
            if *next == to {
                return true;
            }
            current = *next;
        }
        false
    }

    /// 两格赋值之间有读这对格的地方：那里读到的是新旧各一半，换成读 w 就错了。
    fn used_between(&mut self, low_id: i32, high_id: i32, left: &Site, right: &Site) -> bool {
        let Some(sites) = self.uses.get(&(low_id, high_id)) else {
            return false;
        };
        if left.block == right.block {
            let (from, to) = (left.index.min(right.index), left.index.max(right.index));
            return sites
                .iter()
                .any(|(block, index)| *block == left.block && *index > from && *index <= to);
        }
        let mut first = left;
        let mut second = right;
        if !self.straight_to(left.block, right.block) {
            std::mem::swap(&mut first, &mut second);
        }
        let first_site = (first.block, first.index);
        let second_site = (second.block, second.index);
        if sites.iter().any(|(block, index)| {
            (*block == first_site.0 && *index > first_site.1)
                || (*block == second_site.0 && *index <= second_site.1)
        }) {
            return true;
        }
        let mut current = match &self.blocks[&first_site.0]
            .statements
            .last()
            .expect("non-empty")
            .kind
        {
            SemanticStatementKind::Branch { target_block } => *target_block,
            _ => return false,
        };
        while current != second_site.0 {
            if sites.iter().any(|(block, _)| *block == current) {
                return true;
            }
            current = match &self.blocks[&current]
                .statements
                .last()
                .expect("non-empty")
                .kind
            {
                SemanticStatementKind::Branch { target_block } => *target_block,
                _ => return false,
            };
        }
        false
    }

    fn plan(
        &mut self,
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        value_type: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let (
            SemanticExpressionKind::Local { id: low_id, .. },
            SemanticExpressionKind::Local { id: high_id, .. },
        ) = (&low.kind, &high.kind)
        else {
            return None;
        };
        if self.by_ref.contains(low_id) || self.by_ref.contains(high_id) {
            return None;
        }
        let lows = self.assigned.get(low_id)?;
        let highs = self.assigned.get(high_id)?;
        if lows.len() < 2 || highs.len() != lows.len() {
            return None;
        }

        let whole = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_local,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: value_type.clone(),
            evidence: value_type.evidence().clone(),
        });
        let mut sources: Vec<(i32, usize, Vec<SemanticStatement>)> = Vec::new();
        let mut paired: HashSet<i32> = HashSet::new();
        for site in lows {
            let mut partners: Vec<&Site> = Vec::new();
            for other in highs {
                if other.block == site.block
                    || self.straight_to(site.block, other.block)
                    || self.straight_to(other.block, site.block)
                {
                    partners.push(other);
                }
            }
            let [partner] = partners.as_slice() else {
                return None;
            };
            if !paired.insert(partner.block) {
                return None;
            }

            let built: Option<Vec<SemanticStatement>>;
            let (block_id, after);
            if partner.block == site.block {
                block_id = site.block;
                after = site.index.max(partner.index);
                let from = site.index.min(partner.index);
                built = match RegisterValueConstructionFolding::whole_of_lane_pair(
                    &site.value,
                    &partner.value,
                    type_key,
                    self.lookup,
                    self.context,
                ) {
                    Some(value) => {
                        if Self::quiet_between(self.blocks[&block_id], from, after, &value) {
                            Some(vec![SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: whole.clone(),
                                    value: value.clone(),
                                },
                                evidence: value.evidence.clone(),
                            }])
                        } else {
                            None
                        }
                    }
                    // 这条来路上两格不是哪颗现成的值：就是在这里按字段拼出来的一颗（`mov x0, obj; mov x1, 0`）。
                    None => match self.abi {
                        Some(abi) => {
                            let first_value = if site.index < partner.index {
                                &site.value
                            } else {
                                &partner.value
                            };
                            if Self::quiet_between(self.blocks[&block_id], from, after, first_value)
                            {
                                let definitions = self.definitions().clone();
                                RegisterLaneReturnFieldFolding::construct_from_lanes(
                                    &site.value,
                                    &partner.value,
                                    &whole,
                                    value_type,
                                    self.context,
                                    &definitions,
                                    self.lookup,
                                    abi,
                                    value_type.evidence(),
                                )
                                .map(|stmts| stmts.iter().cloned().collect())
                            } else {
                                None
                            }
                        }
                        None => None,
                    },
                };
            } else {
                // 隔着块：先赋的那一格到后一格那里还是它那颗局部，只认「两格是同一颗值」。
                let low_first = self.straight_to(site.block, partner.block);
                if low_first {
                    block_id = partner.block;
                    after = partner.index;
                } else {
                    block_id = site.block;
                    after = site.index;
                }
                let (low_value, high_value) = if low_first {
                    (low.clone(), partner.value.clone())
                } else {
                    (site.value.clone(), high.clone())
                };
                built = match RegisterValueConstructionFolding::whole_of_lane_pair(
                    &low_value,
                    &high_value,
                    type_key,
                    self.lookup,
                    self.context,
                ) {
                    Some(value) => Some(vec![SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: whole.clone(),
                            value: value.clone(),
                        },
                        evidence: value.evidence.clone(),
                    }]),
                    None => None,
                };
            }

            let built = built?;
            if self.used_between(*low_id, *high_id, site, partner) {
                return None;
            }
            sources.push((block_id, after, built));
        }

        self.next_local += 1;
        for (block_id, after, statements) in sources {
            let added = self.additions.entry(block_id).or_default();
            for statement in statements {
                added.push((after, statement));
            }
        }
        Some(whole)
    }

    /// 两次赋值之间只有给别的局部的纯赋值（不调用、不写内存、不改 V 的根局部）：两格读的是同一颗 V。
    fn quiet_between(
        block: &SemanticBlock,
        from: usize,
        to: usize,
        value: &SemanticExpression,
    ) -> bool {
        let roots: HashSet<i32> = SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        for index in (from + 1)..to {
            let SemanticStatementKind::Assign {
                target,
                value: assigned,
            } = &block.statements[index].kind
            else {
                return false;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                return false;
            };
            if roots.contains(target_id) {
                return false;
            }
            if SemanticExpressionWalk::all(Some(assigned))
                .iter()
                .any(|item| {
                    matches!(
                        &item.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. }
                            | SemanticExpressionKind::Await { .. }
                    )
                })
            {
                return false;
            }
        }
        true
    }
}

pub struct JoinedRegisterLaneFolding;

impl JoinedRegisterLaneFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> JoinedRegisterLaneFoldingResult {
        let Some(lookup) = lookup else {
            return JoinedRegisterLaneFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();

        let mut assigned: HashMap<i32, Vec<Site>> = HashMap::new();
        let mut uses: HashMap<(i32, i32), Vec<(i32, usize)>> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned.entry(*id).or_default().push(Site {
                        block: block.id,
                        index,
                        value: value.clone(),
                    });
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((low, high, _, _)) = Self::pair(&expression, lookup, &context) {
                        let low_id = match &low.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        let high_id = match &high.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        uses.entry((low_id, high_id))
                            .or_default()
                            .push((block.id, index));
                    }
                }
            }
        }

        let by_ref = SemanticDefinitions::by_ref_arguments(&method, None);
        let blocks: HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut state = PlanState {
            assigned: &assigned,
            uses: &uses,
            by_ref: &by_ref,
            blocks: &blocks,
            predecessors: None,
            definitions: None,
            method: &method,
            lookup,
            abi,
            context: &context,
            additions: HashMap::new(),
            next_local: method
                .blocks
                .iter()
                .flat_map(|b| b.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .filter_map(|expr| match &expr.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .max()
                .unwrap_or(-1)
                + 1,
        };
        let mut joined: HashMap<(i32, i32), Option<Arc<SemanticExpression>>> = HashMap::new();
        let mut folded = 0i32;
        let mut rewritten: IndexMap<i32, Vec<SemanticStatement>> = IndexMap::new();

        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                // Join 会改 Plan 状态（additions/next_local），闭包里借用 state；
                // map_statement 的闭包是 Fn，state 整体留在闭包外按 FnMut 方式调用——
                // 这里用一层 RefCell 风格的内部可变性不可行，故改为手写语句级映射：
                // 先算 Pair 的 whole，再对整个语句做 map（替换整链的那一个节点）。
                let mut next = statement.clone();
                let mut block_folded = 0i32;
                // 找本句里第一个 Pair 链（C# 按语句重写、每个匹配点各算一次）。
                let pairs: Vec<(
                    Arc<SemanticExpression>,
                    Arc<SemanticExpression>,
                    TypeKey,
                    TypeConstraint,
                )> = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .filter_map(|expr| Self::pair(expr, lookup, &context))
                    .collect();
                for (low, high, type_key, value_type) in &pairs {
                    let low_id = match &low.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    let high_id = match &high.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    if !joined.contains_key(&(low_id, high_id)) {
                        let planned = state.plan(low, high, type_key, value_type);
                        joined.insert((low_id, high_id), planned);
                    }
                    if let Some(Some(whole)) = joined.get(&(low_id, high_id)) {
                        block_folded += 1;
                        let whole = whole.clone();
                        next = SemanticExpressionMap::map_statement(&next, &|expression| {
                            if Self::pair(&expression, lookup, &context)
                                .is_some_and(|(l, h, _, _)| l == *low && h == *high)
                            {
                                return whole.clone();
                            }
                            expression
                        });
                    }
                }
                folded += block_folded;
                if next != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = next;
                }
            }
            if let Some(statements) = statements {
                rewritten.insert(block.id, statements);
            }
        }

        if folded == 0 {
            return JoinedRegisterLaneFoldingResult { method, folded: 0 };
        }

        let mut result: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let changed = rewritten.get(&block.id);
            let statements: Vec<SemanticStatement> = changed
                .cloned()
                .unwrap_or_else(|| block.statements.to_vec());
            let Some(added) = state.additions.get(&block.id) else {
                if changed.is_some() {
                    result.insert(
                        block.id,
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(statements),
                            exception_successors: block.exception_successors.clone(),
                        },
                    );
                }
                continue;
            };
            let mut merged: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in statements.iter().enumerate() {
                merged.push(statement.clone());
                for (after, addition) in added.iter().filter(|(after, _)| *after == index) {
                    let _ = after;
                    merged.push(addition.clone());
                }
            }
            result.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(merged),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        JoinedRegisterLaneFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &result),
            folded,
        }
    }

    /// `insert(insert(Default(T), 0, a), 1, b)`：a、b 是局部，T 是占两格的值类型。
    fn pair(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        TypeKey,
        TypeConstraint,
    )> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != INSERT || arguments.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: inner_name,
            arguments: inner_args,
            ..
        } = &arguments[0].kind
        else {
            return None;
        };
        if inner_name.as_ref() != INSERT || inner_args.len() != 3 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: seed_name,
            arguments: seed_args,
            ..
        } = &inner_args[0].kind
        else {
            return None;
        };
        let seed_ty = &inner_args[0].ty;
        if seed_name.as_ref() != "Default" || !seed_args.is_empty() {
            return None;
        }
        let low = Arc::new(inner_args[2].clone());
        let high = Arc::new(arguments[2].clone());
        if !matches!(&low.kind, SemanticExpressionKind::Local { .. })
            || !matches!(&high.kind, SemanticExpressionKind::Local { .. })
        {
            return None;
        }
        let value_type = match (&expression.ty, seed_ty) {
            (TypeConstraint::ManagedValue { .. }, _) => expression.ty.clone(),
            (_, TypeConstraint::ManagedValue { .. }) => seed_ty.clone(),
            _ => return None,
        };
        let TypeConstraint::ManagedValue { ty: type_key, .. } = &value_type else {
            return None;
        };
        if SemanticConstants::try_int64(&inner_args[1]) != Some(0)
            || SemanticConstants::try_int64(&arguments[1]) != Some(1)
        {
            return None;
        }
        // NOTE(port): `SemanticLoweringSession.IsSpanLike(type)` 未落地，用 by_ref_like 近似。
        if lookup.is_by_ref_like(type_key) == Some(true) {
            return None;
        }
        if lookup.is_value_type(type_key, Some(context)) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(type_key, Some(context))?;
        if size <= LANE_BYTES || size > 2 * LANE_BYTES {
            return None;
        }
        Some((low, high, type_key.clone(), value_type))
    }
}
