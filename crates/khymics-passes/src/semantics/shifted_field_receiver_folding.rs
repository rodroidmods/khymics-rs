//! Port of `Khymics.Decompiler/Semantics/ShiftedFieldReceiverFolding.cs` (574 lines).
//!
//! 还原 LLVM InstCombine 的「预偏移内部指针汇合后再读字段」优化：
//! 当源码为 `c ? obj.fieldA : obj.fieldB`（其中 `off(fieldA) = d1 + U`、`off(fieldB) = d2 + U`）时，
//! Clang 生成 `p = select/phi(base1 + d1, base2 + d2); … = *(p + U)`。
//! 降层常把 `*(p + U)` 提前解成字段链 `p.F1…Fk`（偏移和为 `U`），导致被偏移后的臂静默读错字段并残留指针加法。
//!
//! 本趟按纯字段偏移代数 `(base + delta).F ≡ FieldAt(base, delta + offset(F))` 将每一臂还原为对应字段读：
//! 仅当 `p` 至少有一臂带非零偏移、所有臂都能在 `delta + U` 处解析出与原字段同类型的合法字段、
//! 且 `p` 自身不被用于其他无关用途时改写。通用覆盖单块 `ssa.select` 与多块 PHI。
//!
//! NOTE(port): C# 的 `ReferenceEqualityComparer` 字典在 Rust 里按 `Arc` 指针相等
//! 或结构相等查找（`arguments` 元素是值、走访/改写会重新包 `Arc`，指针身份不保留）。

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::dead_local_elimination::DeadLocalElimination;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::writeback_folding::ADDRESS_WRITEBACK;

pub struct ShiftedFieldReceiverFolding;

struct ChainUse {
    outer_ty: TypeConstraint,
    outer_evidence: EvidenceSet,
    /// 链上各字段键（从根局部往外）。
    chain: Vec<FieldKey>,
}

struct Write {
    block_id: i32,
    index: usize,
    value: Arc<SemanticExpression>,
}

/// 本趟内的布局查询记忆表：上下文（方法声明类型）固定不变，同一宿主同一偏移在
/// 一次 `apply` 里会被反复问（`ssa.select` 各叶、值类型钻取、引用类型逐 4 字节探针），
/// 每次都走一遍事实库的类型匹配/继承链查找是这趟的主要开销。
struct LookupCache<'a> {
    inner: &'a dyn IInstanceFieldLookup,
    context: &'a TypeKey,
    fields: RefCell<HashMap<(TypeKey, i64), Option<InstanceFieldBinding>>>,
    field_offsets: RefCell<HashMap<(TypeKey, FieldKey), Option<i64>>>,
    offsets: RefCell<HashMap<FieldKey, Option<i64>>>,
    unboxed_fields: RefCell<
        HashMap<TypeKey, Option<Vec<(i64, InstanceFieldBinding)>>>,
    >,
    unboxed_sizes: RefCell<HashMap<TypeKey, Option<i32>>>,
    value_types: RefCell<HashMap<TypeKey, Option<bool>>>,
}

impl<'a> LookupCache<'a> {
    fn new(inner: &'a dyn IInstanceFieldLookup, context: &'a TypeKey) -> Self {
        Self {
            inner,
            context,
            fields: RefCell::new(HashMap::new()),
            field_offsets: RefCell::new(HashMap::new()),
            offsets: RefCell::new(HashMap::new()),
            unboxed_fields: RefCell::new(HashMap::new()),
            unboxed_sizes: RefCell::new(HashMap::new()),
            value_types: RefCell::new(HashMap::new()),
        }
    }

    fn find_instance_field(
        &self,
        owner: &TypeKey,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        let key = (owner.clone(), offset);
        if let Some(hit) = self.fields.borrow().get(&key) {
            return hit.clone();
        }
        let computed = self
            .inner
            .find_instance_field(owner, offset, Some(self.context));
        self.fields.borrow_mut().insert(key, computed.clone());
        computed
    }

    fn instance_field_offset_for(&self, owner: &TypeKey, field: &FieldKey) -> Option<i64> {
        let key = (owner.clone(), field.clone());
        if let Some(hit) = self.field_offsets.borrow().get(&key) {
            return *hit;
        }
        let computed = self
            .inner
            .instance_field_offset_for(owner, field, Some(self.context));
        self.field_offsets.borrow_mut().insert(key, computed);
        computed
    }

    fn instance_field_offset(&self, field: &FieldKey) -> Option<i64> {
        if let Some(hit) = self.offsets.borrow().get(field) {
            return *hit;
        }
        let computed = self.inner.instance_field_offset(field);
        self.offsets.borrow_mut().insert(field.clone(), computed);
        computed
    }

    fn complete_unboxed_instance_fields(
        &self,
        owner: &TypeKey,
    ) -> Option<Vec<(i64, InstanceFieldBinding)>> {
        if let Some(hit) = self.unboxed_fields.borrow().get(owner) {
            return hit.clone();
        }
        let computed = self
            .inner
            .complete_unboxed_instance_fields(owner, Some(self.context));
        self.unboxed_fields
            .borrow_mut()
            .insert(owner.clone(), computed.clone());
        computed
    }

    fn unboxed_instance_size(&self, owner: &TypeKey) -> Option<i32> {
        if let Some(hit) = self.unboxed_sizes.borrow().get(owner) {
            return *hit;
        }
        let computed = self
            .inner
            .unboxed_instance_size(owner, Some(self.context));
        self.unboxed_sizes
            .borrow_mut()
            .insert(owner.clone(), computed);
        computed
    }

    fn is_value_type(&self, owner: &TypeKey) -> Option<bool> {
        if let Some(hit) = self.value_types.borrow().get(owner) {
            return *hit;
        }
        let computed = self.inner.is_value_type(owner, Some(self.context));
        self.value_types.borrow_mut().insert(owner.clone(), computed);
        computed
    }
}

fn make_local(id: i32, ty: TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence,
    })
}

fn make_field(
    key: FieldKey,
    receiver: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        },
        ty,
        evidence,
    })
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

impl ShiftedFieldReceiverFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let Some(lookup) = lookup else {
            return (method, 0);
        };
        let context = method.method.declaring_type.clone();
        let cache = LookupCache::new(lookup, &context);

        // 先收集所有根为 Local 的最外层 Field 链（含单层与嵌套，如 x.config.unitName）。
        // 记录每个根 Local 被作为此类字段链访问时的所有不同链（要求所有读取都走同一条偏移链，避免破坏其他用途）。
        let mut chains_by_root: IndexMap<i32, Vec<ChainUse>> = IndexMap::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                Self::collect_outermost_field_chains(stmt, &mut chains_by_root);
            }
        }
        if chains_by_root.is_empty() {
            return (method, 0);
        }

        // 一次遍历同时收集写点、字段接收者推断类型、局部读取计数与最大局部编号。
        let mut all_writes: HashMap<i32, Vec<Write>> = HashMap::new();
        let mut inferred_owner_types: HashMap<i32, TypeKey> = HashMap::new();
        let mut conflicts: Vec<i32> = Vec::new();
        let mut read_counts: HashMap<i32, i32> = HashMap::new();
        let mut next_local = 0i32;
        for block in &method.blocks {
            for (index, stmt) in block.statements.iter().enumerate() {
                fn visit_node(
                    node: &SemanticExpression,
                    next_local: &mut i32,
                    read_counts: &mut HashMap<i32, i32>,
                    inferred_owner_types: &mut HashMap<i32, TypeKey>,
                    conflicts: &mut Vec<i32>,
                ) {
                    if let Some(id) = local_id(node) {
                        *next_local = (*next_local).max(id + 1);
                        *read_counts.entry(id).or_insert(0) += 1;
                    }
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        is_static: false,
                    } = &node.kind
                        && let Some(loc_id) = local_id(receiver)
                    {
                        if let Some(existing) = inferred_owner_types.get(&loc_id) {
                            if !TypeKey::same_definition(existing, &key.declaring_type) {
                                conflicts.push(loc_id);
                            }
                        } else {
                            inferred_owner_types
                                .insert(loc_id, key.declaring_type.clone());
                        }
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let Some(target_id) = local_id(target)
                {
                    all_writes.entry(target_id).or_default().push(Write {
                        block_id: block.id,
                        index,
                        value: value.clone(),
                    });
                }
                // 借走访查代替 `all_statement` 的 Arc 克隆 Vec（每个表达式节点一次分配 + 克隆）。
                match &stmt.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let Some(id) = local_id(target) {
                            next_local = next_local.max(id + 1);
                        }
                        let mut visit = |node: &SemanticExpression| {
                            visit_node(
                                node,
                                &mut next_local,
                                &mut read_counts,
                                &mut inferred_owner_types,
                                &mut conflicts,
                            );
                        };
                        SemanticExpressionWalk::for_each(Some(value), &mut visit);
                    }
                    _ => {
                        let mut visit = |node: &SemanticExpression| {
                            visit_node(
                                node,
                                &mut next_local,
                                &mut read_counts,
                                &mut inferred_owner_types,
                                &mut conflicts,
                            );
                        };
                        SemanticExpressionWalk::for_each_statement(stmt, &mut visit);
                    }
                }
            }
        }
        for id in conflicts {
            inferred_owner_types.remove(&id);
        }

        // 过滤出候选根（偏移链与读计数全部满足）后再惰性收集定义，避免无谓的全方法遍历。
        struct Candidate<'a> {
            root_id: i32,
            uses: &'a [ChainUse],
            field_offset: i64,
            first_ty: TypeConstraint,
        }
        let mut candidates: Vec<Candidate<'_>> = Vec::new();
        for (root_id, uses) in &chains_by_root {
            let Some(writes) = all_writes.get(root_id) else {
                continue;
            };
            if writes.is_empty() {
                continue;
            }

            // 要求该根局部只被用于这些字段链（没有别的直接读取或写内存基址逃逸）。
            if read_counts.get(root_id).copied().unwrap_or(0) != uses.len() as i32 {
                continue;
            }

            // 所有读取必须使用同一段字段偏移链。
            let first_use = &uses[0];
            let Some(field_offset) = Self::total_field_offset(&first_use.chain, &cache)
            else {
                continue;
            };
            let first_ty = first_use.outer_ty.clone();
            if uses.iter().any(|u| {
                Self::total_field_offset(&u.chain, &cache) != Some(field_offset)
                    || !Self::same_result_type(&u.outer_ty, &first_ty)
            }) {
                continue;
            }
            candidates.push(Candidate {
                root_id: *root_id,
                uses,
                field_offset,
                first_ty,
            });
        }
        if candidates.is_empty() {
            return (method, 0);
        }
        let definitions = SemanticDefinitions::collect(&method);

        let mut local_replacements: IndexMap<
            i32,
            (
                Arc<SemanticExpression>,
                IndexMap<(i32, usize), Arc<SemanticExpression>>,
            ),
        > = IndexMap::new();
        // 同一根的所有使用点都替换为同一目标表达式（按根局部编号索引，O(1) 查找）。
        let mut root_replacements: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();

        let mut folded = 0i32;
        for candidate in candidates {
            let root_id = candidate.root_id;
            let uses = candidate.uses;
            let field_offset = candidate.field_offset;
            let first_ty = &candidate.first_ty;
            let Some(writes) = all_writes.get(&root_id) else {
                continue;
            };

            // 单定义且直接为 ssa.select / cselect：直接内联替换每个字段链为 ssa.select(cond, fieldT, fieldF)。
            if writes.len() == 1 {
                let is_select = matches!(
                    &writes[0].value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "ssa.select" | "cselect")
                );
                if is_select {
                    let mut saw_non_zero = false;
                    if let Some(resolved_select) = Self::try_resolve_arm_expression(
                        &writes[0].value,
                        field_offset,
                        first_ty,
                        &definitions,
                        &inferred_owner_types,
                        &cache,
                        &mut saw_non_zero,
                        0,
                    ) && saw_non_zero
                    {
                        root_replacements.insert(root_id, resolved_select);
                        folded += uses.len() as i32;
                        continue;
                    }
                }
            }

            // 多块 PHI（或带偏移的单定义写）：把每条对 rootId 的赋值改写为向新值局部赋解析出的字段表达式。
            let mut saw_shift = false;
            let mut resolved_arms: IndexMap<(i32, usize), Arc<SemanticExpression>> =
                IndexMap::new();
            let mut all_ok = true;
            for write in writes {
                let resolved = Self::try_resolve_arm_expression(
                    &write.value,
                    field_offset,
                    first_ty,
                    &definitions,
                    &inferred_owner_types,
                    &cache,
                    &mut saw_shift,
                    0,
                );
                let Some(resolved) = resolved else {
                    all_ok = false;
                    break;
                };
                resolved_arms.insert((write.block_id, write.index), resolved);
            }

            if !all_ok || !saw_shift {
                continue;
            }

            let value_local = make_local(
                next_local,
                uses[0].outer_ty.clone(),
                uses[0].outer_evidence.clone(),
            );
            next_local += 1;
            local_replacements.insert(root_id, (value_local.clone(), resolved_arms));
            root_replacements.insert(root_id, value_local);
            folded += uses.len() as i32;
        }

        if folded == 0 {
            return (method, 0);
        }

        // 目标表达式都是新建的 Arc，不会与原树中的表达式共享指针；子节点被替换后，
        // 外层字段链的接收者恰好指向目标，据此把整条链折叠成目标（无需结构比较）。
        let mut target_by_ptr: HashMap<usize, Arc<SemanticExpression>> = HashMap::new();
        for target in root_replacements.values() {
            target_by_ptr.insert(Arc::as_ptr(target) as usize, target.clone());
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, stmt) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let Some(target_id) = local_id(target)
                    && let Some(plan) = local_replacements.get(&target_id)
                    && let Some(arm_value) = plan.1.get(&(block.id, index))
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: plan.0.clone(),
                            value: arm_value.clone(),
                        },
                        evidence: stmt.evidence.clone(),
                    });
                    changed = true;
                    continue;
                }

                let replaced = Cell::new(false);
                let mapped = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr: Arc<SemanticExpression>| {
                        if let SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            is_static: false,
                            ..
                        } = &expr.kind
                        {
                            if let Some(root_id) = Self::field_chain_root_local(&expr)
                                && let Some(to) = root_replacements.get(&root_id)
                            {
                                replaced.set(true);
                                return to.clone();
                            }
                            if let Some(to) =
                                target_by_ptr.get(&(Arc::as_ptr(receiver) as usize))
                            {
                                replaced.set(true);
                                return to.clone();
                            }
                        }
                        expr
                    },
                    false,
                );
                if replaced.get() {
                    changed = true;
                }
                statements.push(mapped);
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
            (method, folded)
        } else {
            (
                DeadLocalElimination::apply(SemanticReachability::keep_reachable(
                    &method, &rewritten,
                )),
                folded,
            )
        }
    }

    fn collect_outermost_field_chains(
        stmt: &SemanticStatement,
        by_root: &mut IndexMap<i32, Vec<ChainUse>>,
    ) {
        fn walk(
            expr: &SemanticExpression,
            inside_field_receiver: bool,
            by_root: &mut IndexMap<i32, Vec<ChainUse>>,
        ) {
            if let SemanticExpressionKind::Field {
                receiver,
                is_static: false,
                ..
            } = &expr.kind
            {
                if !inside_field_receiver
                    && let Some((root_id, chain)) =
                        ShiftedFieldReceiverFolding::try_extract_local_root_chain(expr)
                {
                    by_root.entry(root_id).or_default().push(ChainUse {
                        outer_ty: expr.ty.clone(),
                        outer_evidence: expr.evidence.clone(),
                        chain,
                    });
                    return;
                }

                if let Some(receiver) = receiver {
                    walk(receiver, true, by_root);
                }
                return;
            }

            SemanticExpressionWalk::for_each_child(expr, &mut |child| {
                walk(child, false, by_root);
            });
        }

        SemanticExpressionWalk::for_each_root(stmt, &mut |root| {
            walk(root, false, by_root);
        });
    }

    fn try_extract_local_root_chain(outer: &SemanticExpression) -> Option<(i32, Vec<FieldKey>)> {
        let mut reversed: Vec<FieldKey> = Vec::new();
        let mut current: &SemanticExpression = outer;
        loop {
            let SemanticExpressionKind::Field {
                key,
                receiver,
                is_static: false,
            } = &current.kind
            else {
                break;
            };
            reversed.push(key.clone());
            let Some(next) = receiver else {
                return None;
            };
            current = next;
        }

        let root_id = local_id(current)?;
        if reversed.is_empty() {
            return None;
        }
        reversed.reverse();
        Some((root_id, reversed))
    }

    fn total_field_offset(chain: &[FieldKey], cache: &LookupCache) -> Option<i64> {
        let mut total: i64 = 0;
        for key in chain {
            let mut step = cache
                .instance_field_offset_for(&key.declaring_type, key)
                .or_else(|| cache.instance_field_offset(key));
            if step.is_none() {
                step = Self::unboxed_field_offset(key, cache);
            }
            let step = step?;
            total += step;
        }
        Some(total)
    }

    fn unboxed_field_offset(key: &FieldKey, cache: &LookupCache) -> Option<i64> {
        if let Some(fields) = cache.complete_unboxed_instance_fields(&key.declaring_type) {
            for (offset, binding) in fields {
                if binding.key.name == key.name {
                    return Some(offset);
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_resolve_arm_expression(
        expr: &Arc<SemanticExpression>,
        target_offset: i64,
        expected_type: &TypeConstraint,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        inferred_owner_types: &HashMap<i32, TypeKey>,
        cache: &LookupCache,
        saw_non_zero_shift: &mut bool,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 8 {
            return None;
        }

        let current = SemanticDefinitions::deref(expr, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let cond = arguments[0].clone();
            let when_true = Arc::new(arguments[1].clone());
            let when_false = Arc::new(arguments[2].clone());
            let resolved_true = Self::try_resolve_arm_expression(
                &when_true,
                target_offset,
                expected_type,
                definitions,
                inferred_owner_types,
                cache,
                saw_non_zero_shift,
                depth + 1,
            )?;
            let resolved_false = Self::try_resolve_arm_expression(
                &when_false,
                target_offset,
                expected_type,
                definitions,
                inferred_owner_types,
                cache,
                saw_non_zero_shift,
                depth + 1,
            )?;
            let mut node = (*current).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut node.kind {
                *arguments = Arc::from(vec![
                    cond,
                    (*resolved_true).clone(),
                    (*resolved_false).clone(),
                ]);
            }
            node.ty = expected_type.clone();
            return Some(Arc::new(node));
        }

        let (base_expr, delta) = Self::peel_pointer_shift(expr, definitions, 0);
        if delta != 0 {
            *saw_non_zero_shift = true;
        }

        let combined_offset = target_offset + delta;
        if combined_offset < 0 {
            return None;
        }

        let owner = Self::owner_type_of(&base_expr, inferred_owner_types)?;
        Self::resolve_field_at_offset(
            base_expr,
            &owner,
            combined_offset,
            expected_type,
            cache,
            &expr.evidence,
            0,
        )
    }

    fn peel_pointer_shift(
        expr: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> (Arc<SemanticExpression>, i64) {
        if depth > 8 {
            return (expr.clone(), 0);
        }

        let current = SemanticDefinitions::deref(expr, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            let sign: i64 = if operator.as_ref() == "+" { 1 } else { -1 };
            if let Some(r_const) = SemanticConstants::try_int64(right) {
                let (inner_base, inner_delta) =
                    Self::peel_pointer_shift(left, definitions, depth + 1);
                return (inner_base, inner_delta + sign * r_const);
            }
            if operator.as_ref() == "+"
                && let Some(l_const) = SemanticConstants::try_int64(left)
            {
                let (inner_base, inner_delta) =
                    Self::peel_pointer_shift(right, definitions, depth + 1);
                return (inner_base, inner_delta + l_const);
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "ptr.add" | ADDRESS_WRITEBACK)
            && arguments.len() == 2
        {
            let a = Arc::new(arguments[0].clone());
            let b = Arc::new(arguments[1].clone());
            if let Some(b_const) = SemanticConstants::try_int64(&arguments[1]) {
                let (inner_base, inner_delta) =
                    Self::peel_pointer_shift(&a, definitions, depth + 1);
                return (inner_base, inner_delta + b_const);
            }
            if let Some(a_const) = SemanticConstants::try_int64(&arguments[0]) {
                let (inner_base, inner_delta) =
                    Self::peel_pointer_shift(&b, definitions, depth + 1);
                return (inner_base, inner_delta + a_const);
            }
        }

        (expr.clone(), 0)
    }

    fn owner_type_of(
        expr: &Arc<SemanticExpression>,
        inferred_owner_types: &HashMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        match &expr.ty {
            TypeConstraint::ManagedReference { ty: Some(r), .. } => Some(r.clone()),
            TypeConstraint::ManagedValue { ty: v, .. } => Some(v.clone()),
            TypeConstraint::ManagedByRef { ty: Some(b), .. } => Some(b.clone()),
            _ => match local_id(expr) {
                Some(id) => inferred_owner_types.get(&id).cloned(),
                None => None,
            },
        }
    }

    fn resolve_field_at_offset(
        receiver: Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        expected_type: &TypeConstraint,
        cache: &LookupCache,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 || offset < 0 {
            return None;
        }

        if let Some(exact) = cache.find_instance_field(owner, offset) {
            let field_expr = make_field(
                exact.key.clone(),
                receiver.clone(),
                exact.ty.clone(),
                evidence.clone(),
            );
            if Self::same_result_type(&exact.ty, expected_type) {
                return Some(field_expr);
            }

            if let TypeConstraint::ManagedValue { ty: nested, .. } = &exact.ty
                && let Some(drilled) = Self::resolve_field_at_offset(
                    field_expr,
                    nested,
                    0,
                    expected_type,
                    cache,
                    evidence,
                    depth + 1,
                )
            {
                return Some(drilled);
            }
        }

        // 若 offset 落在某个嵌套值类型字段内部，递归钻入该嵌套值类型。
        let owner_is_value = cache.is_value_type(owner) == Some(true);
        if owner_is_value {
            if let Some(unboxed_fields) = cache.complete_unboxed_instance_fields(owner) {
                for (field_off, binding) in unboxed_fields {
                    if let TypeConstraint::ManagedValue { ty: nested, .. } = &binding.ty
                        && offset >= field_off
                        && let Some(size) = cache.unboxed_instance_size(nested)
                        && offset < field_off + size as i64
                    {
                        let parent = make_field(
                            binding.key.clone(),
                            receiver.clone(),
                            binding.ty.clone(),
                            evidence.clone(),
                        );
                        if let Some(inner) = Self::resolve_field_at_offset(
                            parent,
                            nested,
                            offset - field_off,
                            expected_type,
                            cache,
                            evidence,
                            depth + 1,
                        ) {
                            return Some(inner);
                        }
                    }
                }
            }
        } else {
            // 引用类型上的嵌套值类型字段：从 offset 往前找最近的包含该偏移的值类型字段。
            let mut probe = offset - 4;
            while probe >= 16 && offset - probe <= 256 {
                if let Some(parent_binding) = cache.find_instance_field(owner, probe)
                    && let TypeConstraint::ManagedValue { ty: nested, .. } = &parent_binding.ty
                    && let Some(size) = cache.unboxed_instance_size(nested)
                    && offset < probe + size as i64
                {
                    let parent = make_field(
                        parent_binding.key.clone(),
                        receiver.clone(),
                        parent_binding.ty.clone(),
                        evidence.clone(),
                    );
                    if let Some(inner) = Self::resolve_field_at_offset(
                        parent,
                        nested,
                        offset - probe,
                        expected_type,
                        cache,
                        evidence,
                        depth + 1,
                    ) {
                        return Some(inner);
                    }
                }
                probe -= 4;
            }
        }

        None
    }

    fn same_result_type(actual: &TypeConstraint, expected: &TypeConstraint) -> bool {
        match (actual, expected) {
            (
                TypeConstraint::ManagedReference { ty: Some(a), .. },
                TypeConstraint::ManagedReference { ty: Some(e), .. },
            ) => TypeKey::same_definition(a, e),
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: e, .. },
            ) => TypeKey::same_definition(a, e),
            (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: e, .. }) => {
                a == e
            }
            (
                TypeConstraint::Integer { width: a, .. },
                TypeConstraint::Integer { width: e, .. },
            ) => a == e,
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: e, .. }) => {
                TypeKey::same_definition(a, e)
            }
            _ => false,
        }
    }

    fn field_chain_root_local(expr: &SemanticExpression) -> Option<i32> {
        let mut current = expr;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } => current = receiver,
                SemanticExpressionKind::Local { id, .. } => return Some(*id),
                _ => return None,
            }
        }
    }
}
