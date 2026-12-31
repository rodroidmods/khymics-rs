//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Cursors.cs`.
//!
//! 游标换元：强度削减的逆，不看循环形状。
//!
//! Tracing 行走 `SemanticDump::statement`（`semantic_dump.rs` 已落地全形）。
//! `SubstituteCursors` 的 C# 异常兜底以 `catch_unwind` 镜像。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::{AccessPathFolding, AccessPathFoldingResult};
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::{AddressEvaluator, LinearAddress, ScaledTerm};
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 一处出现所在的位置。只有地址、比较、值类型方法的 this 能换；别处出现就换不了。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Place {
    Free,
    Address,
    Compare,
    Receiver,
    /// 早先已当成数组取了元素（`p[i]`）：能换，但单靠这种使用不值得换。
    Element,
}

#[derive(Clone, Debug)]
pub(crate) struct CursorDefinition {
    pub(crate) block: i32,
    pub(crate) index: i32,
    pub(crate) statement: SemanticStatement,
}

impl CursorDefinition {
    pub(crate) fn target(&self) -> Arc<SemanticExpression> {
        match &self.statement.kind {
            SemanticStatementKind::Assign { target, .. } => target.clone(),
            _ => panic!("cursor definition statement is Assign"),
        }
    }

    pub(crate) fn value(&self) -> Arc<SemanticExpression> {
        match &self.statement.kind {
            SemanticStatementKind::Assign { value, .. } => value.clone(),
            _ => panic!("cursor definition statement is Assign"),
        }
    }

    // C# partial surface; currently unwired (`Cursor::local_id` is the used one).
    #[allow(dead_code)]
    pub(crate) fn local_id(&self) -> i32 {
        match &self.target().kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => panic!("cursor definition target is Local"),
        }
    }
}

/// 游标的一次赋值归成 `x = 源 + Σ Terms + Offset`。
#[derive(Clone, Debug)]
pub(crate) struct CursorStep {
    pub(crate) at: CursorDefinition,
    pub(crate) base: Option<Arc<SemanticExpression>>,
    pub(crate) source: Option<i32>,
    pub(crate) terms: Vec<ScaledTerm>,
    pub(crate) offset: i64,
}

#[derive(Clone, Debug)]
pub(crate) struct Cursor {
    pub(crate) local: Arc<SemanticExpression>,
    pub(crate) steps: Vec<CursorStep>,
    pub(crate) stride: i64,
    pub(crate) residue: Option<i64>,
    pub(crate) base: Option<Arc<SemanticExpression>>,
    pub(crate) snapshot: Option<Arc<SemanticExpression>>,
    pub(crate) index: Option<Arc<SemanticExpression>>,
    pub(crate) inline: Option<(Vec<ScaledTerm>, i64)>,
    pub(crate) use_offsets: IndexMap<i64, i32>,
}

impl Cursor {
    pub(crate) fn new(local: Arc<SemanticExpression>, steps: Vec<CursorStep>) -> Self {
        Self {
            local,
            steps,
            stride: 0,
            residue: None,
            base: None,
            snapshot: None,
            index: None,
            inline: None,
            use_offsets: IndexMap::new(),
        }
    }

    pub(crate) fn local_id(&self) -> i32 {
        match &self.local.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => panic!("cursor local is Local"),
        }
    }
}

/// 一处出现求地址的方式（C# `Func<LinearAddress?>` 的 Rust 等价：惰性规格，
/// 在 `address_of` 时按出现点设置求值器后求值）。
#[derive(Clone, Debug)]
pub(crate) enum OccurrenceAddress {
    Evaluate(Arc<SemanticExpression>),
    Load(Arc<SemanticExpression>),
    Store(SemanticStatement),
}

#[derive(Clone)]
pub(crate) struct CursorOccurrence {
    pub(crate) local: i32,
    pub(crate) place: Place,
    pub(crate) address: Option<OccurrenceAddress>,
    pub(crate) link: Option<i32>,
    pub(crate) statement: SemanticStatement,
    pub(crate) point: (i32, i32),
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn binary_arc(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence: evidence.clone(),
    })
}

/// 一次换元尝试（见 `AccessPathFolding::substitute_cursors`）。
pub struct CursorSubstitution {
    method: SemanticMethod,
    lookup: Arc<dyn IInstanceFieldLookup>,
    context: TypeKey,
    rejected: HashSet<i32>,
    /// 同族关系（原局部编号上的并查集）。
    parent: IndexMap<i32, i32>,
    /// 新开的下标 / 基址快照局部 → 它替的那颗原游标。
    owners: IndexMap<i32, i32>,
    /// 按定义式展开的下标局部 → 那个式子。
    inline_indexes: IndexMap<i32, Arc<SemanticExpression>>,
    /// 指针轮的拷贝网成员 → 网外那个数组引用。
    aliases: IndexMap<i32, Arc<SemanticExpression>>,
    next: i32,
    substituted: i32,
}

#[derive(Clone, Debug)]
pub(crate) struct PairSpan {
    pub(crate) statements: Vec<SemanticStatement>,
    pub(crate) later: CursorDefinition,
    pub(crate) guarded: bool,
}

impl CursorSubstitution {
    pub fn tracing() -> bool {
        crate::cached_env!("IL2CPP_TRACE_CURSOR") == Some("1")
    }

    pub fn new(
        method: SemanticMethod,
        lookup: Arc<dyn IInstanceFieldLookup>,
        rejected: HashSet<i32>,
    ) -> Self {
        let context = method.method.declaring_type.clone();
        let mut max = 0i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        Self {
            method,
            lookup,
            context,
            rejected,
            parent: IndexMap::new(),
            owners: IndexMap::new(),
            inline_indexes: IndexMap::new(),
            aliases: IndexMap::new(),
            next: max + 1,
            substituted: 0,
        }
    }

    pub fn substituted(&self) -> i32 {
        self.substituted
    }

    pub fn run(&mut self) -> SemanticMethod {
        let original = self.method.clone();
        let after_offset = self.offset_round(original);
        self.pointer_round(after_offset)
    }

    pub(crate) fn definitions(method: &SemanticMethod) -> IndexMap<i32, Vec<CursorDefinition>> {
        let mut out: IndexMap<i32, Vec<CursorDefinition>> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    out.entry(*id).or_default().push(CursorDefinition {
                        block: block.id,
                        index: index as i32,
                        statement: statement.clone(),
                    });
                }
            }
        }
        out
    }

    pub(crate) fn successors(block: &SemanticBlock) -> Vec<i32> {
        let mut out = Vec::new();
        if let Some(last) = block.statements.last() {
            match &last.kind {
                SemanticStatementKind::Branch { target_block } => {
                    out.push(*target_block);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    out.push(*true_block);
                    out.push(*false_block);
                }
                _ => {}
            }
        }
        out
    }

    fn successors_with_exceptions(block: &SemanticBlock) -> Vec<i32> {
        let mut out = Self::successors(block);
        out.extend(block.exception_successors.iter().copied());
        out
    }

    pub(crate) fn offset_residue(offset: i64, stride: i64) -> i64 {
        if offset >= ManagedArrayType::VECTOR_OFFSET as i64 {
            ManagedArrayType::VECTOR_OFFSET as i64
                + Self::modulo(offset - ManagedArrayType::VECTOR_OFFSET as i64, stride)
        } else {
            Self::modulo(offset, stride)
        }
    }

    pub(crate) fn pointer_residue(offset: i64, stride: i64) -> i64 {
        ManagedArrayType::VECTOR_OFFSET as i64
            + Self::modulo(offset - ManagedArrayType::VECTOR_OFFSET as i64, stride)
    }

    pub(crate) fn gcd(left: i64, right: i64) -> i64 {
        if right == 0 {
            left
        } else {
            Self::gcd(right, left % right)
        }
    }

    pub(crate) fn modulo(value: i64, modulus: i64) -> i64 {
        if modulus == 0 {
            value
        } else {
            let remainder = value % modulus;
            if remainder < 0 {
                remainder + modulus
            } else {
                remainder
            }
        }
    }

    pub(crate) fn constant(
        value: i64,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let const_value = if matches!(ty, TypeConstraint::Integer { width, .. } if width <= 32)
            && value >= i32::MIN as i64
            && value <= i32::MAX as i64
        {
            ConstValue::I32(value as i32)
        } else {
            ConstValue::I64(value)
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: const_value,
                written_to_register: false,
            },
            ty,
            evidence: evidence.clone(),
        })
    }

    // C# partial surface; currently unwired (`Self::constant` is used directly).
    #[allow(dead_code)]
    pub(crate) fn constant_expr(
        value: i64,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Self::constant(value, ty, &evidence)
    }

    pub(crate) fn int32_ty(evidence: EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence,
            is_character: false,
            is_zero_literal: false,
        }
    }

    pub(crate) fn int64_ty(evidence: EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            evidence,
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn trace(&self, what: &str, ids: &[i32]) {
        if Self::tracing() {
            let mut sorted = ids.to_vec();
            sorted.sort_unstable();
            let joined = sorted
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            eprintln!("[cursor] {}\t{}\t{}", self.method.method, what, joined);
        }
    }

    fn trace_escape(&self, occurrence: &CursorOccurrence) -> i32 {
        if Self::tracing() {
            eprintln!(
                "[cursor] {}\tescape {}\t{}",
                self.method.method,
                occurrence.local,
                super::semantic_dump::SemanticDump::statement(&occurrence.statement)
            );
        }
        occurrence.local
    }

    // ---------------------------------------------------------------- 第一轮

    fn offset_round(&mut self, method: SemanticMethod) -> SemanticMethod {
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let definitions = Self::definitions(&method);
        let mut candidates: HashSet<i32> = definitions
            .iter()
            .filter(|(id, list)| {
                list.len() >= 2
                    && !self.rejected.contains(id)
                    && facts.is_covered(**id)
                    && matches!(
                        list[0].target().ty,
                        TypeConstraint::Integer { width: 64, .. } | TypeConstraint::Unknown { .. }
                    )
            })
            .map(|(id, _)| *id)
            .collect();

        loop {
            let mut grew = false;
            for (id, list) in &definitions {
                if list.len() == 1
                    && !candidates.contains(id)
                    && !self.rejected.contains(id)
                    && facts.is_covered(*id)
                    && matches!(
                        list[0].target().ty,
                        TypeConstraint::Integer { width: 64, .. } | TypeConstraint::Unknown { .. }
                    )
                    && Self::mentions(&list[0].value(), &candidates)
                    && Self::linear(&list[0].value(), &facts, Some(&candidates), 0, None)
                        .is_some_and(|a| a.base.is_none())
                    && Self::split_source(
                        &Self::linear(&list[0].value(), &facts, Some(&candidates), 0, None)
                            .unwrap(),
                        &candidates,
                    )
                    .is_some_and(|s| s.0.is_some())
                {
                    candidates.insert(*id);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }

        let mut cursors: IndexMap<i32, Cursor> = IndexMap::new();
        let mut links: Vec<(i32, i32)> = Vec::new();
        loop {
            cursors.clear();
            for (id, list) in &definitions {
                if !candidates.contains(id) {
                    continue;
                }
                let mut steps: Option<Vec<CursorStep>> = Some(Vec::new());
                for definition in list {
                    let Some(address) =
                        Self::linear(&definition.value(), &facts, Some(&candidates), 0, None)
                    else {
                        steps = None;
                        break;
                    };
                    if address.base.is_some() {
                        steps = None;
                        break;
                    }
                    let Some(split) = Self::split_source(&address, &candidates) else {
                        steps = None;
                        break;
                    };
                    steps.as_mut().unwrap().push(CursorStep {
                        at: definition.clone(),
                        base: None,
                        source: split.0,
                        terms: split.1,
                        offset: address.offset,
                    });
                }
                if let Some(steps) = steps {
                    cursors.insert(*id, Cursor::new(list[0].target(), steps));
                }
            }

            let classified_keys: Vec<i32> = cursors.keys().copied().collect();
            self.trace("offset.classified", &classified_keys);
            let classified: HashSet<i32> = classified_keys.iter().copied().collect();
            let mut dropped: HashSet<i32> = HashSet::new();
            let alive = self.settle_offsets(
                &method,
                &mut evaluator,
                &mut cursors,
                &mut links,
                &mut dropped,
            );
            let next: HashSet<i32> = classified.difference(&dropped).copied().collect();
            if next == candidates {
                if !alive {
                    return method;
                }
                break;
            }
            candidates = next;
        }

        for (cursor_id, local) in links.clone() {
            self.union(cursor_id, local);
        }

        let join_data: Vec<(i32, Vec<Option<i32>>)> = cursors
            .values()
            .map(|c| {
                (
                    c.local_id(),
                    c.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
                )
            })
            .collect();
        let ids: Vec<i32> = cursors.keys().copied().collect();
        for id in &ids {
            Self::realign(cursors.get_mut(id).unwrap());
        }
        for (local_id, sources) in &join_data {
            self.join(*local_id, sources);
        }
        for id in &ids {
            let local = cursors[id].local.clone();
            let evidence = local.evidence.clone();
            let ty = Self::int32_ty(evidence.clone());
            let index = self.new_local(ty, &local);
            cursors.get_mut(id).unwrap().index = Some(index);
        }

        self.substituted += cursors.len() as i32;
        let mut resolver = AccessPathResolver::new(self.lookup.clone(), Some(self.context.clone()));
        {
            let facts_for_def = facts.clone();
            resolver.definition =
                Some(Arc::new(move |id: i32| facts_for_def.single_definition(id)));
        }
        let resolver_cell = RefCell::new(resolver);
        let facts_for_compare = facts.clone();
        let compares = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            let mut resolver = resolver_cell.borrow_mut();
            self.simplify(&expression, &facts_for_compare, &mut resolver)
        };
        let replacement = |cursor: &Cursor| -> Arc<SemanticExpression> {
            Self::affine(
                cursor.index.as_ref().unwrap(),
                cursor.stride,
                cursor.residue.unwrap(),
                cursor.local.ty.clone(),
                &cursor.local.evidence,
            )
        };
        self.rewrite(&method, &cursors, &replacement, Some(&compares))
    }

    fn settle_offsets(
        &self,
        method: &SemanticMethod,
        evaluator: &mut AddressEvaluator,
        cursors: &mut IndexMap<i32, Cursor>,
        links: &mut Vec<(i32, i32)>,
        dropped: &mut HashSet<i32>,
    ) -> bool {
        loop {
            Self::prune(
                cursors,
                &|step: &CursorStep| step.source.is_none(),
                dropped,
                &|step: &CursorStep| step.source.is_none() && step.terms.is_empty(),
            );
            if cursors.is_empty() {
                return false;
            }

            let mut strides: IndexMap<i32, i64> = IndexMap::new();
            let mut escaped: HashSet<i32> = HashSet::new();
            links.clear();
            for cursor in cursors.values_mut() {
                cursor.use_offsets.clear();
            }

            let cursor_ids: HashSet<i32> = cursors.keys().copied().collect();
            let occurrences = self.occurrences(method, evaluator, &cursor_ids, true);
            for occurrence in &occurrences {
                if occurrence.place == Place::Compare {
                    continue;
                }
                if !matches!(occurrence.place, Place::Address | Place::Receiver) {
                    let id = self.trace_escape(occurrence);
                    escaped.insert(id);
                    continue;
                }
                let Some(address) = Self::address_of(occurrence, evaluator) else {
                    escaped.insert(occurrence.local);
                    continue;
                };

                let mut term: Option<ScaledTerm> = address
                    .terms
                    .iter()
                    .find(|item| local_id_of(&item.index) == Some(occurrence.local))
                    .cloned();
                let mut rect2d = false;
                if term.is_none()
                    && let Some(rect_base) = &address.base
                    && ManagedArrayType::rank_of(&rect_base.ty) == 2
                {
                    term = address
                        .terms
                        .iter()
                        .find(|item| {
                            item.scale == 1
                                && Self::is_rank_2_row_offset_term(
                                    &item.index,
                                    rect_base,
                                    occurrence.local,
                                )
                        })
                        .cloned();
                    rect2d = term.is_some();
                }
                let Some(term) = term else {
                    continue;
                };

                let stride_opt = if term.scale == 1 {
                    address
                        .base
                        .as_ref()
                        .and_then(|b| self.try_array_stride(&b.ty, rect2d))
                } else {
                    None
                };
                let Some(stride) = stride_opt.filter(|s| *s > 1) else {
                    escaped.insert(occurrence.local);
                    continue;
                };
                if term.scale != 1
                    || address.base.is_none()
                    || matches!(strides.get(&occurrence.local), Some(seen) if *seen != stride)
                {
                    escaped.insert(occurrence.local);
                    continue;
                }
                strides.insert(occurrence.local, stride);
                if let Some(cursor) = cursors.get_mut(&occurrence.local) {
                    *cursor.use_offsets.entry(address.offset).or_insert(0) += 1;
                }
                if let Some(linked) = occurrence.link {
                    links.push((occurrence.local, linked));
                }
            }

            let mut propagated = true;
            while propagated {
                propagated = false;
                let ids: Vec<i32> = cursors.keys().copied().collect();
                for id in &ids {
                    if escaped.contains(id) || strides.contains_key(id) {
                        continue;
                    }
                    let cursor = &cursors[id];
                    if cursor.steps.len() == 1
                        && let Some(source) = cursor.steps[0].source
                        && !escaped.contains(&source)
                        && let Some(source_stride) = strides.get(&source).copied()
                    {
                        strides.insert(*id, source_stride);
                        propagated = true;
                        continue;
                    }

                    let mut consumer_stride: Option<i64> = None;
                    let mut conflict = false;
                    for (consumer_id, consumer) in cursors.iter() {
                        if *consumer_id == *id || escaped.contains(consumer_id) {
                            continue;
                        }
                        if !consumer.steps.iter().any(|s| s.source == Some(*id))
                            || !consumer
                                .steps
                                .iter()
                                .any(|s| s.source == Some(*consumer_id) && s.offset != 0)
                            || !strides.contains_key(consumer_id)
                        {
                            continue;
                        }
                        let c_stride = strides[consumer_id];
                        if let Some(prev) = consumer_stride
                            && prev != c_stride
                        {
                            conflict = true;
                            break;
                        }
                        consumer_stride = Some(c_stride);
                    }

                    if !conflict
                        && let Some(inherited) = consumer_stride
                        && cursor.steps.iter().any(|s| {
                            s.source == Some(*id)
                                && s.offset != 0
                                && inherited != 0
                                && s.offset % inherited == 0
                        })
                        && cursor.steps.iter().all(|s| {
                            inherited != 0
                                && s.offset % inherited == 0
                                && s.terms.iter().all(|t| t.scale % inherited == 0)
                        })
                    {
                        strides.insert(*id, inherited);
                        propagated = true;
                    }
                }
            }

            let escaped_list: Vec<i32> = escaped.iter().copied().collect();
            self.trace("offset.escaped", &escaped_list);
            let strided_keys: Vec<i32> = strides.keys().copied().collect();
            self.trace("offset.strided", &strided_keys);
            let before = cursors.len();
            for id in cursors.keys().copied().collect::<Vec<_>>() {
                if escaped.contains(&id) || !strides.contains_key(&id) {
                    cursors.shift_remove(&id);
                    dropped.insert(id);
                    continue;
                }
                let stride = strides[&id];
                cursors.get_mut(&id).unwrap().stride = stride;
            }

            if cursors.len() != before {
                continue;
            }
            if !self.settle(cursors, Self::offset_residue, dropped) {
                continue;
            }
            return true;
        }
    }

    // ---------------------------------------------------------------- 第二轮

    fn pointer_round(&mut self, method: SemanticMethod) -> SemanticMethod {
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let definitions = Self::definitions(&method);
        let mut candidates: HashSet<i32> = definitions
            .iter()
            .filter(|(id, list)| {
                !self.rejected.contains(id)
                    && facts.is_covered(**id)
                    && Self::is_pointer_slot(&list[0].target().ty)
                    && (list.len() >= 2 || facts.try_pure_definition(**id).is_none())
            })
            .map(|(id, _)| *id)
            .collect();

        let mut grew = true;
        while grew {
            grew = false;
            for (id, list) in &definitions {
                if list.len() == 1
                    && !candidates.contains(id)
                    && !self.rejected.contains(id)
                    && facts.is_covered(*id)
                    && Self::is_pointer_slot(&list[0].target().ty)
                    && Self::mentions(&list[0].value(), &candidates)
                {
                    candidates.insert(*id);
                    grew = true;
                }
            }
        }

        self.aliases = Self::copy_webs(&method, &definitions, &candidates, &facts);
        let alias_keys: Vec<i32> = self.aliases.keys().copied().collect();
        self.trace("pointer.aliases", &alias_keys);
        for key in alias_keys {
            candidates.remove(&key);
        }

        let mut cursors: IndexMap<i32, Cursor> = IndexMap::new();
        loop {
            cursors.clear();
            for (id, list) in &definitions {
                if !candidates.contains(id) {
                    continue;
                }
                let mut steps: Option<Vec<CursorStep>> = Some(Vec::new());
                for definition in list {
                    let Some(address) = Self::linear(
                        &definition.value(),
                        &facts,
                        Some(&candidates),
                        0,
                        Some(&self.aliases),
                    ) else {
                        steps = None;
                        break;
                    };
                    let Some(step) = self.pointer_step(definition, &address, &candidates) else {
                        steps = None;
                        break;
                    };
                    steps.as_mut().unwrap().push(step);
                }
                if let Some(steps) = steps
                    && !steps.iter().all(|step| {
                        step.base.is_some()
                            && step.source.is_none()
                            && step.offset == 0
                            && step.terms.is_empty()
                    })
                {
                    cursors.insert(*id, Cursor::new(list[0].target(), steps));
                }
            }

            let cand_list: Vec<i32> = candidates.iter().copied().collect();
            self.trace("pointer.candidates", &cand_list);
            let classified_keys: Vec<i32> = cursors.keys().copied().collect();
            self.trace("pointer.classified", &classified_keys);
            let classified: HashSet<i32> = classified_keys.iter().copied().collect();
            let mut dropped: HashSet<i32> = HashSet::new();

            loop {
                Self::prune(
                    &mut cursors,
                    &|step: &CursorStep| step.base.is_some(),
                    &mut dropped,
                    &|step: &CursorStep| step.offset == 0 && step.terms.is_empty(),
                );
                let cursor_ids: HashSet<i32> = cursors.keys().copied().collect();
                let strong: HashSet<i32> = self
                    .occurrences(&method, &mut evaluator, &cursor_ids, false)
                    .iter()
                    .filter(|o| !matches!(o.place, Place::Element | Place::Free))
                    .map(|o| o.local)
                    .collect();
                let idle: Vec<i32> = Self::families(&cursors)
                    .into_iter()
                    .filter(|family| {
                        !family.iter().any(|id| {
                            definitions[id].len() >= 2
                                || (facts.try_pure_definition(*id).is_none()
                                    && cursors[id]
                                        .steps
                                        .iter()
                                        .any(|s| s.offset != 0 || !s.terms.is_empty())
                                    && (strong.contains(id)
                                        || cursors[id].steps.iter().any(|s| {
                                            s.terms.iter().any(|term| {
                                                SemanticExpressionWalk::all(Some(&term.index))
                                                    .iter()
                                                    .any(|item| {
                                                        local_id_of(item).is_some_and(|lid| {
                                                            self.owners.contains_key(&lid)
                                                        })
                                                    })
                                            })
                                        })))
                        })
                    })
                    .flatten()
                    .collect();
                if !idle.is_empty() {
                    for id in idle {
                        cursors.shift_remove(&id);
                        dropped.insert(id);
                    }
                    continue;
                }

                if !self.settle(&mut cursors, Self::pointer_residue, &mut dropped) {
                    continue;
                }
                if cursors.is_empty() {
                    break;
                }

                let cursor_ids2: HashSet<i32> = cursors.keys().copied().collect();
                let escaped: HashSet<i32> = self
                    .occurrences(&method, &mut evaluator, &cursor_ids2, false)
                    .iter()
                    .filter(|o| o.place == Place::Free)
                    .map(|o| self.trace_escape(o))
                    .collect();
                let escaped_list: Vec<i32> = escaped.iter().copied().collect();
                self.trace("pointer.escaped", &escaped_list);
                if escaped.is_empty() {
                    break;
                }
                for id in escaped {
                    cursors.shift_remove(&id);
                    dropped.insert(id);
                }
            }

            let mut next: HashSet<i32> = classified.difference(&dropped).copied().collect();
            let mut shrunk = true;
            while shrunk {
                shrunk = false;
                for id in next.clone().iter().copied().collect::<Vec<_>>() {
                    if definitions[&id].len() == 1
                        && let Some(pure) = facts.try_pure_definition(id)
                    {
                        let others: HashSet<i32> =
                            next.iter().copied().filter(|o| *o != id).collect();
                        if !Self::mentions(&pure, &others) {
                            next.remove(&id);
                            shrunk = true;
                        }
                    }
                }
            }

            if next == candidates {
                if cursors.is_empty() {
                    return method;
                }
                break;
            }
            candidates = next;
        }

        self.collect_pointer_uses(&method, &facts, &mut cursors);
        let join_data: Vec<(i32, Vec<Option<i32>>)> = cursors
            .values()
            .map(|c| {
                (
                    c.local_id(),
                    c.steps.iter().map(|s| s.source).collect::<Vec<_>>(),
                )
            })
            .collect();
        let ids: Vec<i32> = cursors.keys().copied().collect();
        for id in &ids {
            Self::realign(cursors.get_mut(id).unwrap());
        }
        for (local_id, sources) in &join_data {
            self.join(*local_id, sources);
        }
        for id in &ids {
            let local = cursors[id].local.clone();
            let evidence = local.evidence.clone();
            let ty = Self::int32_ty(evidence.clone());
            let index = self.new_local(ty, &local);
            cursors.get_mut(id).unwrap().index = Some(index);
        }

        let derived: Vec<Arc<SemanticExpression>> = cursors
            .values()
            .flat_map(|c| c.steps.iter())
            .flat_map(|step| SemanticExpressionWalk::all(Some(&step.at.value())))
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => self.aliases.get(id).cloned(),
                _ => None,
            })
            .collect();
        let old_aliases = std::mem::take(&mut self.aliases);
        self.aliases = old_aliases
            .into_iter()
            .filter(|(_, value)| {
                derived
                    .iter()
                    .any(|v| AccessPathFacts::same_value(v, value))
            })
            .collect();

        self.choose_bases(&method, &mut cursors, &facts);
        self.inline_static(&mut cursors, &facts);
        self.substituted += cursors.len() as i32;

        let mut resolver = AccessPathResolver::new(self.lookup.clone(), Some(self.context.clone()));
        {
            let facts_for_def = facts.clone();
            resolver.definition =
                Some(Arc::new(move |id: i32| facts_for_def.single_definition(id)));
        }
        let resolver_cell = RefCell::new(resolver);
        let facts_for_compare = facts.clone();
        let compares = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            let mut resolver = resolver_cell.borrow_mut();
            self.simplify(&expression, &facts_for_compare, &mut resolver)
        };
        let replacement = |cursor: &Cursor| -> Arc<SemanticExpression> {
            let base = cursor.base.as_ref().unwrap().clone();
            let affine = Self::affine(
                cursor.index.as_ref().unwrap(),
                cursor.stride,
                cursor.residue.unwrap(),
                Self::int64_ty(cursor.local.evidence.clone()),
                &cursor.local.evidence,
            );
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ptr.add"),
                    arguments: Arc::from(vec![(*base).clone(), (*affine).clone()]),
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
                ty: cursor.local.ty.clone(),
                evidence: cursor.local.evidence.clone(),
            })
        };
        self.rewrite(&method, &cursors, &replacement, Some(&compares))
    }

    fn inline_static(&mut self, cursors: &mut IndexMap<i32, Cursor>, facts: &AccessPathFacts) {
        let mut progress = true;
        while progress {
            progress = false;
            for id in cursors.keys().copied().collect::<Vec<_>>() {
                let computed: Option<(
                    Vec<ScaledTerm>,
                    i64,
                    Arc<SemanticExpression>,
                    i64,
                    EvidenceSet,
                    i32,
                )> = {
                    let cursor = &cursors[&id];
                    if cursor.inline.is_some() || cursor.steps.len() != 1 {
                        None
                    } else {
                        let step = &cursor.steps[0];
                        if !step
                            .terms
                            .iter()
                            .all(|term| facts.is_pure_arithmetic(&term.index, 0))
                        {
                            None
                        } else {
                            let mut terms = step.terms.clone();
                            let mut landed = step.offset;
                            let mut ok = true;
                            if let Some(source) = step.source {
                                match cursors.get(&source).and_then(|c| c.inline.clone()) {
                                    Some(outer) => {
                                        terms = Self::combine(&outer.0, &step.terms);
                                        landed += cursors[&source].residue.unwrap()
                                            + outer.1 * cursor.stride;
                                    }
                                    None => {
                                        ok = false;
                                    }
                                }
                            }
                            if ok {
                                let constant = (landed - cursor.residue.unwrap()) / cursor.stride;
                                let index_id = match cursor.index.as_ref().map(|i| &i.kind) {
                                    Some(SemanticExpressionKind::Local { id: iid, .. }) => *iid,
                                    _ => panic!("cursor index is Local"),
                                };
                                Some((
                                    terms,
                                    constant,
                                    cursor.local.clone(),
                                    cursor.stride,
                                    cursor.local.evidence.clone(),
                                    index_id,
                                ))
                            } else {
                                None
                            }
                        }
                    }
                };
                if let Some((terms, constant, local, stride, evidence, index_id)) = computed {
                    let sum = Self::index_sum(None, &terms, stride, constant, &evidence);
                    self.inline_indexes.insert(index_id, sum);
                    let cursor = cursors.get_mut(&id).unwrap();
                    cursor.inline = Some((terms, constant));
                    let _ = local;
                    progress = true;
                }
            }
        }
    }

    fn combine(left: &[ScaledTerm], right: &[ScaledTerm]) -> Vec<ScaledTerm> {
        let mut terms = left.to_vec();
        for term in right {
            if let Some(same) = terms
                .iter()
                .position(|existing| AccessPathFacts::same_value(&existing.index, &term.index))
            {
                terms[same].scale += term.scale;
            } else {
                terms.push(term.clone());
            }
        }
        terms.retain(|term| term.scale != 0);
        terms
    }

    fn pointer_step(
        &self,
        definition: &CursorDefinition,
        address: &LinearAddress,
        candidates: &HashSet<i32>,
    ) -> Option<CursorStep> {
        if let Some(base) = &address.base
            && let Some(source_id) = local_id_of(base)
            && candidates.contains(&source_id)
        {
            return Some(CursorStep {
                at: definition.clone(),
                base: None,
                source: Some(source_id),
                terms: address.terms.to_vec(),
                offset: address.offset,
            });
        }
        if address.base.is_none() {
            let split = Self::split_source(address, candidates)?;
            let source = split.0?;
            return Some(CursorStep {
                at: definition.clone(),
                base: None,
                source: Some(source),
                terms: split.1,
                offset: address.offset,
            });
        }
        let base = address.base.as_ref().unwrap();
        if self.try_array_stride(&base.ty, false).is_some() {
            return Some(CursorStep {
                at: definition.clone(),
                base: Some(base.clone()),
                source: None,
                terms: address.terms.to_vec(),
                offset: address.offset,
            });
        }
        None
    }

    fn collect_pointer_uses(
        &self,
        method: &SemanticMethod,
        facts: &AccessPathFacts,
        cursors: &mut IndexMap<i32, Cursor>,
    ) {
        let ids: HashSet<i32> = cursors.keys().copied().collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && let Some(first) = Self::store_address_arguments(name, arguments)
                {
                    let address = Arc::new(arguments[first].clone());
                    let extra = if arguments.len() > first + 1 {
                        AccessPathFacts::try_integer(&arguments[arguments.len() - 1]).unwrap_or(0)
                    } else {
                        0
                    };
                    Self::count_pointer_use(&address, extra, facts, &ids, cursors);
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                            && !arguments.is_empty() =>
                        {
                            let address = Arc::new(arguments[0].clone());
                            let extra = if arguments.len() > 1 {
                                AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
                            } else {
                                0
                            };
                            Self::count_pointer_use(&address, extra, facts, &ids, cursors);
                        }
                        SemanticExpressionKind::ArrayElement {
                            array,
                            index,
                            second,
                            ..
                        } if second.is_none() => {
                            if let Some(slot) = AccessPathFacts::try_integer(index)
                                && let Some(declared) = self.try_array_stride(&array.ty, false)
                            {
                                Self::count_pointer_use(
                                    array,
                                    ManagedArrayType::VECTOR_OFFSET as i64 + slot * declared,
                                    facts,
                                    &ids,
                                    cursors,
                                );
                            }
                        }
                        SemanticExpressionKind::Call {
                            receiver: Some(receiver),
                            ..
                        } => {
                            Self::count_pointer_use(receiver, 0, facts, &ids, cursors);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn count_pointer_use(
        address: &Arc<SemanticExpression>,
        extra: i64,
        facts: &AccessPathFacts,
        ids: &HashSet<i32>,
        cursors: &mut IndexMap<i32, Cursor>,
    ) {
        if let Some(linear) = Self::linear(address, facts, Some(ids), 0, None)
            && linear.terms.is_empty()
            && let Some(base) = &linear.base
            && let Some(local_id) = local_id_of(base)
            && let Some(cursor) = cursors.get_mut(&local_id)
        {
            let offset = linear.offset + extra;
            *cursor.use_offsets.entry(offset).or_insert(0) += 1;
        }
    }

    fn realign(cursor: &mut Cursor) {
        if cursor.use_offsets.is_empty() || cursor.residue.is_none() {
            return;
        }
        let residue = cursor.residue.unwrap();
        let mut best: Option<(i64, i32, u64)> = None;
        for (key, count) in &cursor.use_offsets {
            let abs = if *key < 0 {
                key.wrapping_neg() as u64
            } else {
                *key as u64
            };
            match best {
                None => best = Some((*key, *count, abs)),
                Some((_, best_count, best_abs))
                    if *count > best_count || (*count == best_count && abs < best_abs) =>
                {
                    best = Some((*key, *count, abs));
                }
                _ => {}
            }
        }
        let offset = best.unwrap().0;
        let preferred = ManagedArrayType::VECTOR_OFFSET as i64 - offset;
        cursor.residue = Some(preferred + Self::modulo(residue - preferred, cursor.stride));
    }

    fn choose_bases(
        &mut self,
        method: &SemanticMethod,
        cursors: &mut IndexMap<i32, Cursor>,
        facts: &AccessPathFacts,
    ) {
        let assignments = Self::definitions(method);
        let by_ref = SemanticDefinitions::by_ref_arguments(method, None);
        let mut decided: HashSet<i32> = HashSet::new();
        let mut progress = true;
        while progress {
            progress = false;
            for id in cursors.keys().copied().collect::<Vec<_>>() {
                if decided.contains(&id) {
                    continue;
                }
                let (local_arc, origin_sources): (Arc<SemanticExpression>, Vec<Option<i32>>) = {
                    let cursor = &cursors[&id];
                    (
                        cursor.local.clone(),
                        cursor
                            .steps
                            .iter()
                            .filter(|s| s.source != Some(id))
                            .map(|s| s.source)
                            .collect(),
                    )
                };
                if origin_sources
                    .iter()
                    .flatten()
                    .any(|source| !decided.contains(source))
                {
                    continue;
                }
                let bases: Vec<Arc<SemanticExpression>> = {
                    let cursor = &cursors[&id];
                    cursor
                        .steps
                        .iter()
                        .filter(|s| s.source != Some(id))
                        .filter_map(|step| {
                            if let Some(base) = &step.base {
                                Some(base.clone())
                            } else if let Some(source) = step.source {
                                cursors.get(&source).and_then(|c| c.base.clone())
                            } else {
                                None
                            }
                        })
                        .collect()
                };

                if bases.is_empty() {
                    let ty = local_arc.ty.clone();
                    let snapshot = self.new_local(ty, &local_arc);
                    let cursor = cursors.get_mut(&id).unwrap();
                    cursor.snapshot = Some(snapshot.clone());
                    cursor.base = Some(snapshot);
                } else if bases.iter().all(|item| {
                    facts.is_stable(item)
                        || Self::is_snapshot(cursors, item)
                        || Self::settled(method, facts, cursors, &assignments, &by_ref, item, id)
                }) && bases
                    .iter()
                    .all(|item| AccessPathFacts::same_value(item, &bases[0]))
                {
                    let base = bases[0].clone();
                    cursors.get_mut(&id).unwrap().base = Some(base);
                } else {
                    let ty = bases[0].ty.clone();
                    let snapshot = self.new_local(ty, &local_arc);
                    let cursor = cursors.get_mut(&id).unwrap();
                    cursor.snapshot = Some(snapshot.clone());
                    cursor.base = Some(snapshot);
                }
                decided.insert(id);
                progress = true;
            }
        }

        for id in cursors.keys().copied().collect::<Vec<_>>() {
            if decided.contains(&id) {
                continue;
            }
            let typed = {
                let cursor = &cursors[&id];
                cursor
                    .steps
                    .iter()
                    .find_map(|s| s.base.as_ref().map(|b| b.ty.clone()))
                    .or_else(|| {
                        cursors
                            .values()
                            .flat_map(|other| {
                                other
                                    .steps
                                    .iter()
                                    .filter_map(|s| s.base.as_ref().map(|b| b.ty.clone()))
                            })
                            .next()
                    })
                    .unwrap_or_else(|| cursor.local.ty.clone())
            };
            let local_arc = cursors[&id].local.clone();
            let snapshot = self.new_local(typed, &local_arc);
            let cursor = cursors.get_mut(&id).unwrap();
            cursor.snapshot = Some(snapshot.clone());
            cursor.base = Some(snapshot);
        }
    }

    fn is_snapshot(cursors: &IndexMap<i32, Cursor>, expression: &SemanticExpression) -> bool {
        let Some(local_id) = local_id_of(expression) else {
            return false;
        };
        cursors
            .values()
            .find(|other| {
                other
                    .snapshot
                    .as_deref()
                    .is_some_and(|s| local_id_of(s) == Some(local_id))
            })
            .is_some_and(|owner| {
                owner
                    .steps
                    .iter()
                    .filter(|s| s.source != Some(owner.local_id()))
                    .count()
                    == 1
            })
    }

    fn settled(
        method: &SemanticMethod,
        _facts: &AccessPathFacts,
        cursors: &IndexMap<i32, Cursor>,
        assignments: &IndexMap<i32, Vec<CursorDefinition>>,
        by_ref: &indexmap::IndexSet<i32>,
        expression: &SemanticExpression,
        cursor_id: i32,
    ) -> bool {
        let Some(id) = local_id_of(expression) else {
            return false;
        };
        let Some(written) = assignments.get(&id) else {
            return false;
        };
        if by_ref.contains(&id) {
            return false;
        }
        if method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        }) {
            return false;
        }
        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut starts: Vec<CursorDefinition> = Vec::new();
        let mut pending: Vec<i32> = vec![cursor_id];
        let mut seen: HashSet<i32> = HashSet::new();
        while let Some(current_id) = pending.pop() {
            if !seen.insert(current_id) {
                continue;
            }
            let Some(current) = cursors.get(&current_id) else {
                continue;
            };
            for step in &current.steps {
                starts.push(step.at.clone());
                if let Some(source) = step.source
                    && cursors.contains_key(&source)
                {
                    pending.push(source);
                }
            }
        }
        !starts
            .iter()
            .any(|start| Self::reaches(&blocks, start, written))
    }

    fn reaches(
        blocks: &IndexMap<i32, &SemanticBlock>,
        start: &CursorDefinition,
        targets: &[CursorDefinition],
    ) -> bool {
        if targets
            .iter()
            .any(|t| t.block == start.block && t.index > start.index)
        {
            return true;
        }
        let Some(start_block) = blocks.get(&start.block) else {
            return false;
        };
        let mut visited: HashSet<i32> = HashSet::new();
        let mut work: Vec<i32> = Self::successors_with_exceptions(start_block);
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if targets.iter().any(|t| t.block == id) {
                return true;
            }
            for successor in Self::successors_with_exceptions(block) {
                work.push(successor);
            }
        }
        false
    }

    fn copy_webs(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Vec<CursorDefinition>>,
        candidates: &HashSet<i32>,
        facts: &AccessPathFacts,
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut aliases: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        if method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        }) {
            return aliases;
        }

        let copies: HashSet<i32> = definitions
            .iter()
            .filter(|(id, list)| {
                candidates.contains(id)
                    && list.iter().all(|def| {
                        matches!(
                            def.value().kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        )
                    })
            })
            .map(|(id, _)| *id)
            .collect();

        fn connect(
            id: i32,
            definitions: &IndexMap<i32, Vec<CursorDefinition>>,
            copies: &HashSet<i32>,
            indices: &mut IndexMap<i32, i32>,
            lowlinks: &mut IndexMap<i32, i32>,
            stack: &mut Vec<i32>,
            components: &mut Vec<Vec<i32>>,
            order: &mut i32,
        ) {
            indices.insert(id, *order);
            lowlinks.insert(id, *order);
            *order += 1;
            stack.push(id);
            for definition in &definitions[&id] {
                let value = definition.value();
                let Some(from) = local_id_of(&value) else {
                    continue;
                };
                if !copies.contains(&from) {
                    continue;
                }
                if !indices.contains_key(&from) {
                    connect(
                        from,
                        definitions,
                        copies,
                        indices,
                        lowlinks,
                        stack,
                        components,
                        order,
                    );
                    let low_from = lowlinks[&from];
                    let entry = lowlinks.get_mut(&id).unwrap();
                    *entry = (*entry).min(low_from);
                } else if stack.contains(&from) {
                    let idx_from = indices[&from];
                    let entry = lowlinks.get_mut(&id).unwrap();
                    *entry = (*entry).min(idx_from);
                }
            }
            if lowlinks[&id] != indices[&id] {
                return;
            }
            let mut component = Vec::new();
            loop {
                let popped = stack.pop().unwrap();
                component.push(popped);
                if popped == id {
                    break;
                }
            }
            components.push(component);
        }

        let mut indices: IndexMap<i32, i32> = IndexMap::new();
        let mut lowlinks: IndexMap<i32, i32> = IndexMap::new();
        let mut stack: Vec<i32> = Vec::new();
        let mut components: Vec<Vec<i32>> = Vec::new();
        let mut order = 0i32;
        for id in definitions.keys() {
            if copies.contains(id) && !indices.contains_key(id) {
                connect(
                    *id,
                    definitions,
                    &copies,
                    &mut indices,
                    &mut lowlinks,
                    &mut stack,
                    &mut components,
                    &mut order,
                );
            }
        }

        let mut held: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for component in &components {
            let members: HashSet<i32> = component.iter().copied().collect();
            let inputs: Vec<Arc<SemanticExpression>> = component
                .iter()
                .flat_map(|id| definitions[id].iter())
                .map(|def| def.value())
                .filter(|value| {
                    !(matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if members.contains(id)))
                })
                .map(|value| {
                    if let SemanticExpressionKind::Local { id, .. } = &value.kind
                        && let Some(flowed) = held.get(id)
                    {
                        flowed.clone()
                    } else {
                        value
                    }
                })
                .collect();
            let single = !inputs.is_empty()
                && inputs
                    .iter()
                    .all(|input| AccessPathFacts::same_value(input, &inputs[0]));
            for id in component {
                held.insert(
                    *id,
                    if single {
                        inputs[0].clone()
                    } else {
                        definitions[id][0].target()
                    },
                );
                if single {
                    aliases.insert(*id, inputs[0].clone());
                }
            }
        }

        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let by_ref = SemanticDefinitions::by_ref_arguments(method, None);
        for (id, value) in aliases.clone().iter() {
            let root = local_id_of(value);
            let settled = AccessPathFacts::is_base_type(&value.ty)
                && facts.is_trusted_base(value).0
                && (facts.is_stable(value)
                    || (root.is_some_and(|r| !by_ref.contains(&r))
                        && root.is_some_and(|r| definitions.contains_key(&r))
                        && !definitions[id].iter().any(|definition| {
                            Self::reaches(&blocks, definition, &definitions[&root.unwrap()])
                        })));
            if !settled {
                aliases.shift_remove(id);
            }
        }
        aliases
    }

    fn split_source(
        address: &LinearAddress,
        candidates: &HashSet<i32>,
    ) -> Option<(Option<i32>, Vec<ScaledTerm>)> {
        let mut source: Option<i32> = None;
        let mut rest = Vec::new();
        for term in address.terms.iter() {
            if term.scale == 1
                && let Some(local) = local_id_of(&term.index)
                && candidates.contains(&local)
            {
                if source.is_some() {
                    return None;
                }
                source = Some(local);
                continue;
            }
            rest.push(term.clone());
        }
        Some((source, rest))
    }

    fn is_pointer_slot(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(_), .. })
            || matches!(ty, TypeConstraint::ManagedByRef { ty: Some(_), .. })
            || matches!(ty, TypeConstraint::NativePointer { .. })
            || matches!(ty, TypeConstraint::Integer { width: 64, .. })
            || matches!(ty, TypeConstraint::Unknown { .. })
    }

    fn mentions(expression: &Arc<SemanticExpression>, locals: &HashSet<i32>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| local_id_of(item).is_some_and(|id| locals.contains(&id)))
    }

    fn prune(
        cursors: &mut IndexMap<i32, Cursor>,
        has_origin: &dyn Fn(&CursorStep) -> bool,
        dropped: &mut HashSet<i32>,
        is_still: &dyn Fn(&CursorStep) -> bool,
    ) {
        loop {
            let mut changed = false;
            let ids: HashSet<i32> = cursors.keys().copied().collect();
            let mut mentioned: HashSet<i32> = HashSet::new();
            for cursor in cursors.values() {
                for step in &cursor.steps {
                    let mut exprs: Vec<Arc<SemanticExpression>> =
                        step.terms.iter().map(|t| t.index.clone()).collect();
                    if let Some(base) = &step.base {
                        exprs.push(base.clone());
                    }
                    for expr in exprs {
                        for item in SemanticExpressionWalk::all(Some(&expr)) {
                            if let Some(id) = local_id_of(&item)
                                && ids.contains(&id)
                            {
                                mentioned.insert(id);
                            }
                        }
                    }
                }
            }
            for id in mentioned {
                cursors.shift_remove(&id);
                dropped.insert(id);
                changed = true;
            }

            for family in Self::families(cursors) {
                if family
                    .iter()
                    .all(|id| cursors[id].steps.iter().all(|s| is_still(s)))
                {
                    for id in family {
                        cursors.shift_remove(&id);
                        dropped.insert(id);
                    }
                    changed = true;
                }
            }

            for id in cursors.keys().copied().collect::<Vec<_>>() {
                if cursors[&id].steps.iter().any(|s| {
                    s.source
                        .is_some_and(|source| !cursors.contains_key(&source))
                }) {
                    cursors.shift_remove(&id);
                    changed = true;
                }
            }

            let mut grounded: HashSet<i32> = cursors
                .iter()
                .filter(|(_, cursor)| cursor.steps.iter().any(|s| has_origin(s)))
                .map(|(id, _)| *id)
                .collect();
            let mut grew = true;
            while grew {
                grew = false;
                for (id, cursor) in cursors.iter() {
                    if !grounded.contains(id)
                        && cursor
                            .steps
                            .iter()
                            .any(|s| s.source.is_some_and(|source| grounded.contains(&source)))
                    {
                        grounded.insert(*id);
                        grew = true;
                    }
                }
            }

            for id in cursors
                .keys()
                .copied()
                .filter(|id| !grounded.contains(id))
                .collect::<Vec<_>>()
            {
                cursors.shift_remove(&id);
                changed = true;
            }

            if !changed {
                break;
            }
        }
    }

    fn families(cursors: &IndexMap<i32, Cursor>) -> Vec<Vec<i32>> {
        fn find(parent: &mut IndexMap<i32, i32>, id: i32) -> i32 {
            if parent[&id] == id {
                id
            } else {
                let root = find(parent, parent[&id]);
                parent.insert(id, root);
                root
            }
        }
        let mut parent: IndexMap<i32, i32> = cursors.keys().map(|id| (*id, *id)).collect();
        for cursor in cursors.values() {
            for step in &cursor.steps {
                if let Some(source) = step.source
                    && parent.contains_key(&source)
                {
                    let root_cursor = find(&mut parent, cursor.local_id());
                    let root_source = find(&mut parent, source);
                    parent.insert(root_cursor, root_source);
                }
            }
        }
        let mut groups: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for id in cursors.keys() {
            let root = find(&mut parent, *id);
            groups.entry(root).or_default().push(*id);
        }
        groups.into_values().collect()
    }

    fn settle(
        &self,
        cursors: &mut IndexMap<i32, Cursor>,
        residue_fn: fn(i64, i64) -> i64,
        dropped: &mut HashSet<i32>,
    ) -> bool {
        for cursor in cursors.values_mut() {
            cursor.residue = None;
            if cursor.stride == 0 {
                let bases: Vec<TypeConstraint> = cursor
                    .steps
                    .iter()
                    .filter_map(|s| s.base.as_ref().map(|b| b.ty.clone()))
                    .collect();
                for base_ty in bases {
                    let stride = self.try_array_stride(&base_ty, false).unwrap_or(0);
                    if cursor.stride == 0 {
                        cursor.stride = stride;
                    } else if cursor.stride != stride {
                        cursor.stride = -1;
                    }
                }
            }
        }

        let mut conflicted: HashSet<i32> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for id in cursors.keys().copied().collect::<Vec<_>>() {
                if conflicted.contains(&id) {
                    continue;
                }
                let steps: Vec<CursorStep> = cursors[&id].steps.clone();
                for step in &steps {
                    if let Some(missing) = step.source
                        && !cursors.contains_key(&missing)
                    {
                        conflicted.insert(id);
                        break;
                    }

                    let source_stride: Option<i64> = match step.source {
                        Some(source) if source != id => cursors.get(&source).map(|c| c.stride),
                        _ => None,
                    };
                    if let Some(stride) = source_stride
                        && stride > 0
                        && cursors[&id].stride == 0
                    {
                        cursors.get_mut(&id).unwrap().stride = stride;
                        changed = true;
                    } else if let Some(other) = source_stride
                        && other != 0
                        && other != cursors[&id].stride
                    {
                        conflicted.insert(id);
                        break;
                    }

                    if cursors[&id].stride <= 0 {
                        continue;
                    }
                    let landed: Option<i64> = match step.source {
                        None => Some(step.offset),
                        Some(from) if from == id => None,
                        Some(from) => cursors
                            .get(&from)
                            .and_then(|c| c.residue)
                            .map(|r| r + step.offset),
                    };
                    let Some(at) = landed else {
                        continue;
                    };
                    let stride = cursors[&id].stride;
                    if cursors[&id].residue.is_none() {
                        cursors.get_mut(&id).unwrap().residue = Some(residue_fn(at, stride));
                        changed = true;
                    } else if Self::modulo(at - cursors[&id].residue.unwrap(), stride) != 0 {
                        conflicted.insert(id);
                        break;
                    }
                }
            }
        }

        for (id, cursor) in cursors.iter() {
            if cursor.stride <= 0
                || cursor.residue.is_none()
                || cursor
                    .steps
                    .iter()
                    .any(|s| s.terms.iter().any(|t| t.scale % cursor.stride != 0))
                || cursor.steps.iter().any(|s| {
                    s.source == Some(*id) && cursor.stride != 0 && s.offset % cursor.stride != 0
                })
            {
                conflicted.insert(*id);
            }
        }

        for id in &conflicted {
            cursors.shift_remove(id);
            dropped.insert(*id);
        }
        conflicted.is_empty()
    }

    fn occurrences(
        &self,
        method: &SemanticMethod,
        evaluator: &mut AddressEvaluator,
        cursor_ids: &HashSet<i32>,
        link_values: bool,
    ) -> Vec<CursorOccurrence> {
        let _ = evaluator;
        let mut found = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let point = (block.id, index as i32);
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if local_id_of(target).is_some_and(|id| cursor_ids.contains(&id)) =>
                    {
                        let _ = value;
                    }
                    SemanticStatementKind::Assign { target, value }
                        if link_values && local_id_of(target).is_some() =>
                    {
                        let linked = local_id_of(target).unwrap();
                        Self::visit_occurrence(
                            self,
                            value,
                            Place::Address,
                            Some(OccurrenceAddress::Evaluate(value.clone())),
                            Some(linked),
                            statement,
                            point,
                            cursor_ids,
                            &mut found,
                        );
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            Self::visit_occurrence(
                                self,
                                target,
                                Place::Free,
                                None,
                                None,
                                statement,
                                point,
                                cursor_ids,
                                &mut found,
                            );
                        }
                        Self::visit_occurrence(
                            self,
                            value,
                            Place::Free,
                            None,
                            None,
                            statement,
                            point,
                            cursor_ids,
                            &mut found,
                        );
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name, arguments, ..
                    } if Self::store_address_arguments(name, arguments).is_some() => {
                        let first = Self::store_address_arguments(name, arguments).unwrap();
                        for (argument_index, argument) in arguments.iter().enumerate() {
                            let is_address = argument_index >= first;
                            Self::visit_occurrence(
                                self,
                                &Arc::new(argument.clone()),
                                if is_address {
                                    Place::Address
                                } else {
                                    Place::Free
                                },
                                if is_address {
                                    Some(OccurrenceAddress::Store(statement.clone()))
                                } else {
                                    None
                                },
                                None,
                                statement,
                                point,
                                cursor_ids,
                                &mut found,
                            );
                        }
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            Self::visit_occurrence(
                                self,
                                &root,
                                Place::Free,
                                None,
                                None,
                                statement,
                                point,
                                cursor_ids,
                                &mut found,
                            );
                        }
                    }
                }
            }
        }
        found
    }

    fn visit_occurrence(
        owner: &CursorSubstitution,
        expression: &Arc<SemanticExpression>,
        place: Place,
        address: Option<OccurrenceAddress>,
        link: Option<i32>,
        statement: &SemanticStatement,
        point: (i32, i32),
        cursor_ids: &HashSet<i32>,
        found: &mut Vec<CursorOccurrence>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if cursor_ids.contains(id) => {
                found.push(CursorOccurrence {
                    local: *id,
                    place,
                    address: address.clone(),
                    link: if place == Place::Address { link } else { None },
                    statement: statement.clone(),
                    point,
                });
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                for argument in arguments.iter() {
                    Self::visit_occurrence(
                        owner,
                        &Arc::new(argument.clone()),
                        Place::Address,
                        Some(OccurrenceAddress::Load(expression.clone())),
                        None,
                        statement,
                        point,
                        cursor_ids,
                        found,
                    );
                }
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "call.memcpy" | "call.memmove" | "call.memset"
            ) =>
            {
                for argument in arguments.iter() {
                    let arg = Arc::new(argument.clone());
                    Self::visit_occurrence(
                        owner,
                        &arg,
                        Place::Address,
                        Some(OccurrenceAddress::Evaluate(arg.clone())),
                        None,
                        statement,
                        point,
                        cursor_ids,
                        found,
                    );
                }
                return;
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
            ) =>
            {
                Self::visit_occurrence(
                    owner,
                    left,
                    Place::Compare,
                    None,
                    None,
                    statement,
                    point,
                    cursor_ids,
                    found,
                );
                Self::visit_occurrence(
                    owner,
                    right,
                    Place::Compare,
                    None,
                    None,
                    statement,
                    point,
                    cursor_ids,
                    found,
                );
                return;
            }
            SemanticExpressionKind::Call {
                method,
                receiver: Some(receiver),
                arguments,
                structure_return,
                ..
            } if method.as_ref().is_some_and(|m| {
                owner
                    .lookup
                    .is_value_type(&m.declaring_type, Some(&owner.context))
                    == Some(true)
            }) =>
            {
                Self::visit_occurrence(
                    owner,
                    receiver,
                    Place::Receiver,
                    Some(OccurrenceAddress::Evaluate(receiver.clone())),
                    None,
                    statement,
                    point,
                    cursor_ids,
                    found,
                );
                for argument in arguments.iter() {
                    Self::visit_occurrence(
                        owner,
                        &Arc::new(argument.clone()),
                        Place::Free,
                        None,
                        None,
                        statement,
                        point,
                        cursor_ids,
                        found,
                    );
                }
                if let Some(sret) = structure_return {
                    Self::visit_occurrence(
                        owner,
                        sret,
                        Place::Free,
                        None,
                        None,
                        statement,
                        point,
                        cursor_ids,
                        found,
                    );
                }
                return;
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                ..
            } => {
                Self::visit_occurrence(
                    owner,
                    array,
                    Place::Element,
                    None,
                    None,
                    statement,
                    point,
                    cursor_ids,
                    found,
                );
                Self::visit_occurrence(
                    owner,
                    index,
                    Place::Free,
                    None,
                    None,
                    statement,
                    point,
                    cursor_ids,
                    found,
                );
                return;
            }
            _ => {}
        }

        let through = place != Place::Free && Self::is_arithmetic(expression);
        for child in SemanticExpressionWalk::children(expression) {
            Self::visit_occurrence(
                owner,
                &child,
                if through { place } else { Place::Free },
                if through { address.clone() } else { None },
                if through { link } else { None },
                statement,
                point,
                cursor_ids,
                found,
            );
        }
    }

    fn address_of(
        occurrence: &CursorOccurrence,
        evaluator: &mut AddressEvaluator,
    ) -> Option<LinearAddress> {
        let spec = occurrence.address.as_ref()?;
        evaluator.use_site = Some(occurrence.point);
        evaluator.statement = Some(occurrence.statement.clone());
        let result = match spec {
            OccurrenceAddress::Evaluate(expr) => evaluator.evaluate(expr).0,
            OccurrenceAddress::Load(expr) => AccessPathFolding::load_address(expr, evaluator).0,
            OccurrenceAddress::Store(statement) => Self::store_linear(statement, evaluator),
        };
        evaluator.use_site = None;
        evaluator.statement = None;
        result
    }

    fn store_address_arguments(name: &str, arguments: &[SemanticExpression]) -> Option<usize> {
        match name {
            "store.unknown" if matches!(arguments.len(), 2 | 3) => Some(1),
            "store.compound" if arguments.len() == 2 => Some(1),
            "store.compound" if arguments.len() >= 3 => {
                if AccessPathFacts::try_integer(&arguments[arguments.len() - 1]).is_some() {
                    Some(arguments.len() - 2)
                } else {
                    Some(arguments.len() - 1)
                }
            }
            _ => None,
        }
    }

    fn store_linear(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
    ) -> Option<LinearAddress> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() == "store.compound" {
            if arguments.len() >= 3
                && let Some(offset) = AccessPathFacts::try_integer(&arguments[arguments.len() - 1])
            {
                let base = Arc::new(arguments[arguments.len() - 2].clone());
                return evaluator.evaluate_with_displacement(&base, offset).0;
            }
            if arguments.len() >= 2 {
                let last = Arc::new(arguments[arguments.len() - 1].clone());
                return evaluator.evaluate(&last).0;
            }
            return None;
        }
        AccessPathFolding::store_address(statement, evaluator).map(|(_, address)| address)
    }

    fn is_arithmetic(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "+" | "-" | "*" | "<<" | "|" | "or")
            }
            SemanticExpressionKind::Unary { operator, .. } => matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            ),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "ptr.add"
                    | "ptr.subtract"
                    | "arm64.add"
                    | "arm64.sub"
                    | "arm64.sbfiz"
                    | "arm64.ubfiz"
                    | "arm64.address_writeback"
                    | "arm64.store_writeback"
            ),
            _ => false,
        }
    }

    fn rewrite(
        &self,
        method: &SemanticMethod,
        cursors: &IndexMap<i32, Cursor>,
        replacement: &dyn Fn(&Cursor) -> Arc<SemanticExpression>,
        compares: Option<&dyn Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
    ) -> SemanticMethod {
        let mut steps: HashMap<(i32, i32), (i32, CursorStep)> = HashMap::new();
        for (cursor_id, cursor) in cursors.iter() {
            for step in &cursor.steps {
                steps.insert((step.at.block, step.at.index), (*cursor_id, step.clone()));
            }
        }
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some((cursor_id, step)) = steps.get(&(block.id, index as i32)) {
                    let cursor = &cursors[cursor_id];
                    statements.extend(Self::reassign(cursor, step, cursors));
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let Some(copied_id) = local_id_of(target)
                    && self.aliases.contains_key(&copied_id)
                {
                    continue;
                }
                let rewrite_fn = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(cursor) = cursors.get(id)
                    {
                        return replacement(cursor);
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(value) = self.aliases.get(id)
                    {
                        return value.clone();
                    }
                    match compares {
                        Some(f) => f(expression),
                        None => expression,
                    }
                };
                statements.push(SemanticExpressionRewrite::statement(
                    statement,
                    &rewrite_fn,
                    false,
                ));
            }
            blocks.push(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        AccessPathFolding::with_blocks(method, blocks)
    }

    fn reassign(
        cursor: &Cursor,
        step: &CursorStep,
        cursors: &IndexMap<i32, Cursor>,
    ) -> Vec<SemanticStatement> {
        let evidence = step.at.statement.evidence.clone();
        let stride = cursor.stride;
        let residue = cursor.residue.unwrap();
        let mut out = Vec::new();
        if let Some(snapshot) = &cursor.snapshot
            && step.source != Some(cursor.local_id())
        {
            let value = if let Some(base) = &step.base {
                base.clone()
            } else {
                cursors[&step.source.unwrap()].base.clone().unwrap()
            };
            out.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: snapshot.clone(),
                    value,
                },
                evidence: evidence.clone(),
            });
        }

        let mut start: Option<Arc<SemanticExpression>> = None;
        let mut terms = step.terms.clone();
        let landed: i64;
        if let Some(source) = step.source {
            let from = &cursors[&source];
            let mut landed_value = from.residue.unwrap() + step.offset;
            if source != cursor.local_id()
                && let Some(outer) = &from.inline
            {
                terms = Self::combine(&outer.0, &step.terms);
                landed_value += outer.1 * stride;
            } else {
                start = from.index.clone();
            }
            landed = landed_value;
        } else {
            landed = step.offset;
        }

        out.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: cursor.index.clone().unwrap(),
                value: Self::index_sum(
                    start,
                    &terms,
                    stride,
                    (landed - residue) / stride,
                    &evidence,
                ),
            },
            evidence,
        });
        out
    }

    fn index_sum(
        start: Option<Arc<SemanticExpression>>,
        terms: &[ScaledTerm],
        stride: i64,
        constant: i64,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let ty = Self::int32_ty(evidence.clone());
        let mut sum = start;
        for term in terms {
            let factor = term.scale / stride;
            let product = if matches!(&term.index.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
            {
                term.index.ty.clone()
            } else {
                ty.clone()
            };
            let part = if factor == 1 {
                term.index.clone()
            } else {
                binary_arc(
                    "*",
                    term.index.clone(),
                    Self::constant(factor, product.clone(), evidence),
                    product,
                    evidence,
                )
            };
            sum = Some(match sum {
                None => part,
                Some(s) => binary_arc("+", s, part, ty.clone(), evidence),
            });
        }
        let Some(sum) = sum else {
            return Self::constant(constant, ty, evidence);
        };
        match constant {
            0 => sum,
            c if c > 0 => binary_arc(
                "+",
                sum.clone(),
                Self::constant(c, ty.clone(), evidence),
                ty,
                evidence,
            ),
            c => binary_arc(
                "-",
                sum.clone(),
                Self::constant(c.wrapping_neg(), ty.clone(), evidence),
                ty,
                evidence,
            ),
        }
    }

    fn affine(
        index: &Arc<SemanticExpression>,
        stride: i64,
        residue: i64,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let scaled = if stride == 1 {
            index.clone()
        } else {
            binary_arc(
                "*",
                index.clone(),
                Self::constant(stride, ty.clone(), evidence),
                ty.clone(),
                evidence,
            )
        };
        if residue == 0 {
            scaled
        } else {
            binary_arc(
                "+",
                scaled,
                Self::constant(residue, ty.clone(), evidence),
                ty,
                evidence,
            )
        }
    }

    fn simplify(
        &self,
        expression: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        resolver: &mut AccessPathResolver,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
            ) && (self.is_substituted(left) || self.is_substituted(right)) =>
            {
                let Some(lhs) =
                    Self::linear(&self.expand(left), facts, None, 0, Some(&self.aliases))
                else {
                    return expression.clone();
                };
                let Some(rhs) =
                    Self::linear(&self.expand(right), facts, None, 0, Some(&self.aliases))
                else {
                    return expression.clone();
                };
                let stride: i64;
                if lhs.base.is_some() || rhs.base.is_some() {
                    let (Some(left_base), Some(right_base)) = (&lhs.base, &rhs.base) else {
                        return expression.clone();
                    };
                    if !AccessPathFacts::same_value(left_base, right_base) {
                        return expression.clone();
                    }
                    let Some(found) = self.try_array_stride(&left_base.ty, false) else {
                        return expression.clone();
                    };
                    stride = found;
                } else {
                    if lhs
                        .terms
                        .iter()
                        .chain(rhs.terms.iter())
                        .any(|t| t.scale == i64::MIN)
                    {
                        return expression.clone();
                    }
                    stride = lhs
                        .terms
                        .iter()
                        .chain(rhs.terms.iter())
                        .fold(0i64, |gcd, term| Self::gcd(gcd, term.scale.wrapping_abs()));
                    if stride <= 0 {
                        return expression.clone();
                    }
                }
                let delta = rhs.offset.wrapping_sub(lhs.offset);
                if delta % stride != 0
                    || lhs
                        .terms
                        .iter()
                        .chain(rhs.terms.iter())
                        .any(|t| t.scale % stride != 0)
                {
                    return expression.clone();
                }
                let op_trimmed: Arc<str> = Arc::from(operator.trim_end_matches('u'));
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: op_trimmed,
                        left: Self::index_sum(None, &lhs.terms, stride, 0, &expression.evidence),
                        right: Self::index_sum(
                            None,
                            &rhs.terms,
                            stride,
                            delta / stride,
                            &expression.evidence,
                        ),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                receiver: Some(receiver),
                ..
            } if self.is_substituted(receiver)
                && self
                    .lookup
                    .is_value_type(&method.declaring_type, Some(&self.context))
                    == Some(true) =>
            {
                let access = TypeConstraint::ManagedValue {
                    ty: method.declaring_type.clone(),
                    evidence: expression.evidence.clone(),
                };
                let resolved =
                    Self::linear(&self.expand(receiver), facts, None, 0, Some(&self.aliases))
                        .filter(|address| address.base.is_some())
                        .and_then(|address| {
                            resolver.resolve(&address, &access, &expression.evidence)
                        });
                match resolved {
                    Some(slot) => {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::Call { receiver: r, .. } = &mut kind {
                            *r = Some(slot);
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                    None => expression.clone(),
                }
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if self.is_substituted(receiver) => self
                .try_field_over_substituted_element(expression, facts, resolver)
                .unwrap_or_else(|| expression.clone()),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                ..
            } if self.is_substituted(array)
                && !self.is_substituted(index)
                && self.try_array_stride(&array.ty, false).is_some() =>
            {
                let declared = self.try_array_stride(&array.ty, false).unwrap();
                let at = Self::linear(&self.expand(array), facts, None, 0, Some(&self.aliases))
                    .filter(|a| a.base.is_some());
                let index_lin =
                    Self::linear(&self.expand(index), facts, None, 0, Some(&self.aliases))
                        .filter(|a| a.base.is_none());
                match (at, index_lin) {
                    (Some(at), Some(index_lin)) => {
                        let mut terms = at.terms.to_vec();
                        for term in index_lin.terms.iter() {
                            terms.push(ScaledTerm {
                                index: term.index.clone(),
                                scale: term.scale.wrapping_mul(declared),
                            });
                        }
                        let address = LinearAddress {
                            base: at.base.clone(),
                            terms: Arc::from(terms),
                            offset: at
                                .offset
                                .wrapping_add(ManagedArrayType::VECTOR_OFFSET as i64)
                                .wrapping_add(index_lin.offset.wrapping_mul(declared)),
                            runtime_descriptor_only: false,
                        };
                        resolver
                            .resolve(&address, &expression.ty, &expression.evidence)
                            .unwrap_or_else(|| expression.clone())
                    }
                    _ => expression.clone(),
                }
            }
            _ => expression.clone(),
        }
    }

    fn expand(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if self.inline_indexes.is_empty() {
            return expression.clone();
        }
        let rewrite_fn = |item: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind
                && let Some(inline) = self.inline_indexes.get(id)
            {
                inline.clone()
            } else {
                item
            }
        };
        SemanticExpressionRewrite::expression(expression.clone(), &rewrite_fn, false)
    }

    fn is_substituted(&self, expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| local_id_of(item).is_some_and(|id| self.owners.contains_key(&id)))
    }

    fn linear(
        expression: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        atoms: Option<&HashSet<i32>>,
        depth: i32,
        aliases: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<LinearAddress> {
        if depth > 24 {
            return None;
        }

        if matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && let Some(value) = AccessPathFacts::try_integer(expression)
        {
            return Some(LinearAddress::constant(value));
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if let Some(alias) = aliases.and_then(|a| a.get(id)) {
                return Self::linear(alias, facts, atoms, depth + 1, aliases);
            }
            if atoms.is_some_and(|set| set.contains(id)) {
                return Some(if AccessPathFacts::is_base_type(&expression.ty) {
                    LinearAddress::of_base(expression.clone())
                } else {
                    LinearAddress::of_index(expression.clone())
                });
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "arm64.address_writeback" | "arm64.store_writeback"
            )
            && arguments.len() == 2
        {
            let a = Arc::new(arguments[0].clone());
            let b = Arc::new(arguments[1].clone());
            return Self::sum(
                Self::linear(&a, facts, atoms, depth + 1, aliases),
                Self::linear(&b, facts, atoms, depth + 1, aliases),
                1,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "+"
        {
            return Self::sum(
                Self::linear(left, facts, atoms, depth + 1, aliases),
                Self::linear(right, facts, atoms, depth + 1, aliases),
                1,
            );
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "ptr.subtract" | "arm64.sub")
            && arguments.len() == 2
        {
            let a = Arc::new(arguments[0].clone());
            let b = Arc::new(arguments[1].clone());
            return Self::sum(
                Self::linear(&a, facts, atoms, depth + 1, aliases),
                Self::linear(&b, facts, atoms, depth + 1, aliases),
                -1,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "-"
        {
            return Self::sum(
                Self::linear(left, facts, atoms, depth + 1, aliases),
                Self::linear(right, facts, atoms, depth + 1, aliases),
                -1,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "*"
            && let Some(factor) = AccessPathFacts::try_integer(right)
        {
            return Self::times(Self::linear(left, facts, atoms, depth + 1, aliases), factor);
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "*"
            && let Some(factor) = AccessPathFacts::try_integer(left)
        {
            return Self::times(
                Self::linear(right, facts, atoms, depth + 1, aliases),
                factor,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "<<"
            && let Some(shift) = AccessPathFacts::try_integer(right)
            && (0..=16).contains(&shift)
        {
            return Self::times(
                Self::linear(left, facts, atoms, depth + 1, aliases),
                1i64 << shift,
            );
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "arm64.sbfiz" | "arm64.ubfiz")
            && arguments.len() == 3
            && let Some(lsb) = AccessPathFacts::try_integer(&arguments[1])
            && (0..=16).contains(&lsb)
            && AccessPathFacts::try_integer(&arguments[2]) == Some(32)
        {
            let inserted = Arc::new(arguments[0].clone());
            return Self::times(
                Self::linear(&inserted, facts, atoms, depth + 1, aliases),
                1i64 << lsb,
            );
        }

        if let SemanticExpressionKind::Binary {
            operator: outer_op,
            left,
            right: down,
        } = &expression.kind
            && outer_op.as_ref() == ">>"
            && let SemanticExpressionKind::Binary {
                operator: inner_op,
                left: widened,
                right: up,
            } = &left.kind
            && inner_op.as_ref() == "<<"
            && AccessPathFacts::try_integer(up) == Some(32)
            && let Some(down_bits) = AccessPathFacts::try_integer(down)
            && (16..=32).contains(&down_bits)
        {
            return Self::times(
                Self::linear(widened, facts, atoms, depth + 1, aliases),
                1i64 << (32 - down_bits),
            );
        }

        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            )
        {
            return Self::linear(operand, facts, atoms, depth + 1, aliases);
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(definition) = facts.try_pure_definition(*id)
        {
            return Self::linear(&definition, facts, atoms, depth + 1, aliases);
        }

        let mut expr_arc = expression.clone();
        if let TypeConstraint::ManagedValue { ty: array_key, .. } = &expr_arc.ty
            && ManagedArrayType::is_array_key(array_key)
        {
            let evidence = expr_arc.ty.evidence().clone();
            expr_arc = Arc::new(SemanticExpression {
                kind: expr_arc.kind.clone(),
                ty: TypeConstraint::ManagedReference {
                    ty: Some(array_key.clone()),
                    evidence,
                },
                evidence: expr_arc.evidence.clone(),
            });
        }

        if AccessPathFacts::is_base_type(&expr_arc.ty) {
            if atoms.is_none() || facts.is_trusted_base(&expr_arc).0 {
                return Some(LinearAddress::of_base(expr_arc));
            }
            return None;
        }

        if matches!(
            expr_arc.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Unknown { .. }
        ) && matches!(
            expr_arc.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Unary { .. }
        ) {
            return Some(LinearAddress::of_index(expr_arc));
        }
        None
    }

    fn sum(
        left: Option<LinearAddress>,
        right: Option<LinearAddress>,
        sign: i64,
    ) -> Option<LinearAddress> {
        let (left, right) = (left?, right?);
        if right.base.is_some() && (sign != 1 || left.base.is_some()) {
            return None;
        }
        let mut terms = left.terms.to_vec();
        for term in right.terms.iter() {
            if let Some(same) = terms
                .iter()
                .position(|existing| AccessPathFacts::same_value(&existing.index, &term.index))
            {
                terms[same].scale = terms[same]
                    .scale
                    .wrapping_add(sign.wrapping_mul(term.scale));
            } else {
                terms.push(ScaledTerm {
                    index: term.index.clone(),
                    scale: sign.wrapping_mul(term.scale),
                });
            }
        }
        terms.retain(|term| term.scale != 0);
        Some(LinearAddress {
            base: left.base.clone().or_else(|| right.base.clone()),
            terms: Arc::from(terms),
            offset: left.offset.wrapping_add(sign.wrapping_mul(right.offset)),
            runtime_descriptor_only: false,
        })
    }

    fn times(value: Option<LinearAddress>, factor: i64) -> Option<LinearAddress> {
        let value = value?;
        if value.base.is_some() {
            return None;
        }
        let terms = value
            .terms
            .iter()
            .map(|term| ScaledTerm {
                index: term.index.clone(),
                scale: term.scale.wrapping_mul(factor),
            })
            .collect::<Vec<_>>();
        Some(LinearAddress {
            base: None,
            terms: Arc::from(terms),
            offset: value.offset.wrapping_mul(factor),
            runtime_descriptor_only: false,
        })
    }

    pub fn unresolved(&mut self, method: &SemanticMethod) -> HashSet<i32> {
        let mut owners: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let before = owners.len();
            if let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
            {
                let first = Self::store_address_arguments(name, arguments);
                for (index, argument) in arguments.iter().enumerate() {
                    let in_pointer = first.is_none_or(|f| index >= f);
                    self.scan(&Arc::new(argument.clone()), in_pointer, &mut owners);
                }
            } else {
                for root in SemanticExpressionWalk::roots(statement) {
                    self.scan(&root, false, &mut owners);
                }
            }
            if Self::tracing() && owners.len() != before {
                eprintln!(
                    "[cursor] {}\tleft\t{}",
                    self.method.method,
                    super::semantic_dump::SemanticDump::statement(statement)
                );
            }
        }

        let families: HashSet<i32> = owners.iter().map(|id| self.find(*id)).collect();
        let parent_keys: Vec<i32> = self.parent.keys().copied().collect();
        parent_keys
            .into_iter()
            .filter(|id| families.contains(&self.find(*id)))
            .collect()
    }

    fn scan(
        &self,
        expression: &Arc<SemanticExpression>,
        in_pointer: bool,
        owners: &mut HashSet<i32>,
    ) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if in_pointer && let Some(owner) = self.owners.get(id) {
                owners.insert(*owner);
            }
            return;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && matches!(
                name.as_ref(),
                "call.memcpy" | "call.memmove" | "call.memset"
            )
        {
            return;
        }
        let pointer = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => true,
            SemanticExpressionKind::ArrayElement { .. } => false,
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. } => {
                in_pointer
                    || AccessPathFacts::is_base_type(&expression.ty)
                    || matches!(expression.ty, TypeConstraint::NativePointer { .. })
            }
            _ => in_pointer,
        };
        for child in SemanticExpressionWalk::children(expression) {
            self.scan(&child, pointer, owners);
        }
    }

    fn new_local(
        &mut self,
        ty: TypeConstraint,
        owner: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let id = self.next;
        self.next += 1;
        let local = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty,
            evidence: owner.evidence.clone(),
        });
        let owner_id = local_id_of(owner).expect("cursor owner is Local");
        self.owners.insert(id, owner_id);
        self.find(owner_id);
        local
    }

    fn join(&mut self, local_id: i32, sources: &[Option<i32>]) {
        self.find(local_id);
        for source in sources.iter().flatten() {
            self.union(local_id, *source);
        }
    }

    fn find(&mut self, id: i32) -> i32 {
        let Some(parent) = self.parent.get(&id).copied() else {
            self.parent.insert(id, id);
            return id;
        };
        if parent == id {
            return id;
        }
        let root = self.find(parent);
        self.parent.insert(id, root);
        root
    }

    fn union(&mut self, left: i32, right: i32) {
        let a = self.find(left);
        let b = self.find(right);
        if a != b {
            self.parent.insert(a, b);
        }
    }

    fn try_field_over_substituted_element(
        &self,
        outer: &Arc<SemanticExpression>,
        facts: &AccessPathFacts,
        resolver: &mut AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        let mut chain: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut current = outer.clone();
        loop {
            let receiver = match &current.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => Some(receiver.clone()),
                _ => None,
            };
            let Some(receiver) = receiver else {
                break;
            };
            chain.push(current.clone());
            current = receiver;
        }

        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } = &current.kind
        else {
            return None;
        };
        if !self.is_substituted(array) || self.is_substituted(index) {
            return None;
        }
        let declared = self.try_array_stride(&array.ty, false)?;
        let at = Self::linear(&self.expand(array), facts, None, 0, Some(&self.aliases))
            .filter(|a| a.base.is_some())?;
        let index_lin = Self::linear(&self.expand(index), facts, None, 0, Some(&self.aliases))
            .filter(|a| a.base.is_none())?;

        let mut field_offset: i64 = 0;
        let mut owner_type = current.ty.clone();
        for member in chain.iter().rev() {
            let SemanticExpressionKind::Field { key, .. } = &member.kind else {
                return None;
            };
            let TypeConstraint::ManagedValue { ty: owner_key, .. } = &owner_type else {
                return None;
            };
            let step = resolver.offset_of_name(owner_key, &key.name)?;
            field_offset += step;
            owner_type = member.ty.clone();
        }

        let mut terms = at.terms.to_vec();
        for term in index_lin.terms.iter() {
            terms.push(ScaledTerm {
                index: term.index.clone(),
                scale: term.scale.wrapping_mul(declared),
            });
        }
        let address = LinearAddress {
            base: at.base.clone(),
            terms: Arc::from(terms),
            offset: at
                .offset
                .wrapping_add(ManagedArrayType::VECTOR_OFFSET as i64)
                .wrapping_add(index_lin.offset.wrapping_mul(declared))
                .wrapping_add(field_offset),
            runtime_descriptor_only: false,
        };
        resolver.resolve(&address, &outer.ty, &outer.evidence)
    }

    pub(crate) fn is_get_length_1(node: &SemanticExpression, arr: &SemanticExpression) -> bool {
        let mut current = node;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            ) {
                break;
            }
            current = operand;
        }
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
        {
            display_name.as_ref() == "GetLength"
                && arguments.len() == 1
                && AccessPathFacts::try_integer(&arguments[0]) == Some(1)
                && AccessPathFacts::same_value(receiver, &Arc::new(arr.clone()))
        } else {
            false
        }
    }

    pub(crate) fn peel_local(node: &SemanticExpression) -> i32 {
        let mut current = node;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            ) {
                break;
            }
            current = operand;
        }
        local_id_of(current).unwrap_or(-1)
    }

    pub(crate) fn is_rank_2_row_offset_term(
        expression: &SemanticExpression,
        array: &SemanticExpression,
        cursor_local_id: i32,
    ) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        if operator.as_ref() != "*" {
            return false;
        }
        (Self::is_get_length_1(left, array) && Self::peel_local(right) == cursor_local_id)
            || (Self::is_get_length_1(right, array) && Self::peel_local(left) == cursor_local_id)
    }

    fn refine_value_element(&self, parsed: &TypeConstraint) -> TypeConstraint {
        super::array_addressing::ArrayAddressing::refine_value_element(
            parsed,
            Some(self.lookup.as_ref()),
            Some(&self.context),
        )
    }

    fn try_element_stride(&self, element: &TypeConstraint) -> Option<i64> {
        super::array_addressing::ArrayAddressing::try_element_stride(
            element,
            Some(self.lookup.as_ref()),
            Some(&self.context),
        )
        .map(|s| s as i64)
    }

    fn try_array_stride(&self, ty: &TypeConstraint, allow_rank2: bool) -> Option<i64> {
        let mut owned = ty.clone();
        if let TypeConstraint::ManagedValue { ty: value_key, .. } = &owned
            && ManagedArrayType::is_array_key(value_key)
        {
            owned = TypeConstraint::ManagedReference {
                ty: Some(value_key.clone()),
                evidence: owned.evidence().clone(),
            };
        }
        if !matches!(owned, TypeConstraint::ManagedReference { ty: Some(_), .. }) {
            return None;
        }
        if !ManagedArrayType::is_array(&owned) {
            return None;
        }
        if !(ManagedArrayType::is_single_dimensional(&owned)
            || (allow_rank2 && ManagedArrayType::rank_of(&owned) == 2))
        {
            return None;
        }
        let parsed = ManagedArrayType::try_element(&owned)?;
        let element = self.refine_value_element(&parsed);
        let value = self.try_element_stride(&element)?;
        if value <= 0 {
            return None;
        }
        Some(value)
    }

    pub fn merge_lockstep_indexes(&self, method: SemanticMethod) -> SemanticMethod {
        let definitions = Self::definitions(&method);
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let by_ref = SemanticDefinitions::by_ref_arguments(&method, None);
        let mut replacements: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();

        let entries: Vec<(i32, Vec<CursorDefinition>)> =
            definitions.iter().map(|(k, v)| (*k, v.clone())).collect();
        for (id, list) in &entries {
            if !self.owners.contains_key(id)
                || list.len() != 2
                || !matches!(list[0].target().ty, TypeConstraint::Integer { .. })
                || by_ref.contains(id)
            {
                continue;
            }
            let Some((k_init, k_step, k_base, a, step_by)) =
                Self::lockstep(&method, &definitions, &by_ref, *id, list)
            else {
                continue;
            };
            for (other, other_list) in &entries {
                if *other == *id
                    || self.owners.contains_key(other)
                    || other_list.len() != 2
                    || by_ref.contains(other)
                    || !matches!(other_list[0].target().ty, TypeConstraint::Integer { .. })
                {
                    continue;
                }
                let Some((i_init, i_step, i_base, mut b, other_step)) =
                    Self::lockstep(&method, &definitions, &by_ref, *other, other_list)
                else {
                    continue;
                };
                if other_step != step_by {
                    continue;
                }
                let Some(inits) = Self::span(&method, &k_init, &i_init) else {
                    continue;
                };
                let Some(steps_span) = Self::span(&method, &k_step, &i_step) else {
                    continue;
                };
                if !Self::quiet(&inits, *id, *other, k_base.as_ref(), &facts)
                    || !Self::quiet(&steps_span, *id, *other, None, &facts)
                {
                    continue;
                }

                let same_base = (k_base.is_none() == i_base.is_none())
                    && (k_base.is_none()
                        || AccessPathFacts::same_value(
                            &Self::root(&facts, k_base.as_ref().unwrap()),
                            &Self::root(&facts, i_base.as_ref().unwrap()),
                        ));
                let from_counter = k_base
                    .as_deref()
                    .is_some_and(|kb| local_id_of(kb) == Some(*other))
                    && (inits.later.block == k_init.block && inits.later.index == k_init.index);
                let stable_bases = !same_base
                    && !from_counter
                    && (k_base.is_some() || i_base.is_some())
                    && (k_base.is_none() || Self::is_stable_leaf(&facts, k_base.as_ref().unwrap()))
                    && (i_base.is_none() || Self::is_stable_leaf(&facts, i_base.as_ref().unwrap()));
                if !same_base && !from_counter && !stable_bases {
                    continue;
                }
                if from_counter {
                    b = 0;
                }

                let counter = i_init.target();
                let mut merged = counter.clone();
                if stable_bases {
                    if let Some(kb) = &k_base {
                        merged = binary_arc(
                            "+",
                            merged,
                            kb.clone(),
                            counter.ty.clone(),
                            &counter.evidence,
                        );
                    }
                    if let Some(ib) = &i_base {
                        merged = binary_arc(
                            "-",
                            merged,
                            ib.clone(),
                            counter.ty.clone(),
                            &counter.evidence,
                        );
                    }
                }
                replacements.insert(*id, Self::shifted(&merged, a.wrapping_sub(b)));
                break;
            }
        }

        if replacements.is_empty() {
            return method;
        }

        let produced: RefCell<HashSet<usize>> = RefCell::new(
            replacements
                .values()
                .filter(|value| !matches!(value.kind, SemanticExpressionKind::Local { .. }))
                .map(|value| Arc::as_ptr(value) as usize)
                .collect(),
        );
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && local_id_of(target).is_some_and(|tid| replacements.contains_key(&tid))
                {
                    continue;
                }
                let rewrite_fn = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(counter) = replacements.get(id)
                    {
                        return counter.clone();
                    }
                    if let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &expression.kind
                        && matches!(operator.as_ref(), "+" | "-")
                        && produced.borrow().contains(&(Arc::as_ptr(left) as usize))
                        && let Some(shift) = AccessPathFacts::try_integer(right)
                    {
                        let folded = Self::shifted(
                            left,
                            if operator.as_ref() == "+" {
                                shift
                            } else {
                                shift.wrapping_neg()
                            },
                        );
                        if !matches!(folded.kind, SemanticExpressionKind::Local { .. }) {
                            produced.borrow_mut().insert(Arc::as_ptr(&folded) as usize);
                        }
                        return folded;
                    }
                    expression
                };
                statements.push(SemanticExpressionRewrite::statement(
                    statement,
                    &rewrite_fn,
                    false,
                ));
            }
            blocks.push(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        AccessPathFolding::with_blocks(&method, blocks)
    }

    fn is_stable_leaf(facts: &AccessPathFacts, expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) && facts.is_stable(expression)
    }

    fn lockstep(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Vec<CursorDefinition>>,
        by_ref: &indexmap::IndexSet<i32>,
        id: i32,
        list: &[CursorDefinition],
    ) -> Option<(
        CursorDefinition,
        CursorDefinition,
        Option<Arc<SemanticExpression>>,
        i64,
        i64,
    )> {
        let mut init: Option<CursorDefinition> = None;
        let mut step: Option<CursorDefinition> = None;
        let mut basis: Option<Arc<SemanticExpression>> = None;
        let mut start: i64 = 0;
        let mut by: i64 = 0;
        for definition in list {
            if let Some(increment) = Self::advance(method, definitions, by_ref, id, definition) {
                step = Some(definition.clone());
                by = increment;
                continue;
            }
            let value = definition.value();
            match &value.kind {
                SemanticExpressionKind::Constant { .. }
                    if AccessPathFacts::try_integer(&value).is_some() =>
                {
                    init = Some(definition.clone());
                    start = AccessPathFacts::try_integer(&value).unwrap();
                }
                SemanticExpressionKind::Local { id: lid, .. } if *lid != id => {
                    init = Some(definition.clone());
                    basis = Some(value.clone());
                }
                SemanticExpressionKind::Parameter { .. } => {
                    init = Some(definition.clone());
                    basis = Some(value.clone());
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-")
                    && matches!(
                        left.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                    && local_id_of(left) != Some(id)
                    && AccessPathFacts::try_integer(right).is_some() =>
                {
                    let amount = AccessPathFacts::try_integer(right).unwrap();
                    init = Some(definition.clone());
                    basis = Some(left.clone());
                    start = if operator.as_ref() == "+" {
                        amount
                    } else {
                        amount.wrapping_neg()
                    };
                }
                _ if !SemanticExpressionWalk::all(Some(&value))
                    .iter()
                    .any(|item| local_id_of(item) == Some(id)) =>
                {
                    init = Some(definition.clone());
                    basis = Some(value.clone());
                }
                _ => {}
            }
        }
        match (init, step) {
            (Some(init), Some(step)) if by != 0 => Some((init, step, basis, start, by)),
            _ => None,
        }
    }

    fn advance(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Vec<CursorDefinition>>,
        by_ref: &indexmap::IndexSet<i32>,
        self_id: i32,
        step_def: &CursorDefinition,
    ) -> Option<i64> {
        let mut value = step_def.value();
        let mut by: i64 = 0;
        for depth in 0..8 {
            let operand: Arc<SemanticExpression>;
            match &value.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+"
                    && local_id_of(left).is_some()
                    && AccessPathFacts::try_integer(right).is_some() =>
                {
                    operand = left.clone();
                    by += AccessPathFacts::try_integer(right).unwrap();
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+"
                    && local_id_of(right).is_some()
                    && AccessPathFacts::try_integer(left).is_some() =>
                {
                    operand = right.clone();
                    by += AccessPathFacts::try_integer(left).unwrap();
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "-"
                    && local_id_of(left).is_some()
                    && AccessPathFacts::try_integer(right).is_some() =>
                {
                    operand = left.clone();
                    by -= AccessPathFacts::try_integer(right).unwrap();
                }
                SemanticExpressionKind::Local { .. } if depth > 0 => {
                    operand = value.clone();
                }
                _ => return None,
            }

            let operand_id = local_id_of(&operand)?;
            if operand_id == self_id {
                return Some(by);
            }
            let temporaries = definitions.get(&operand_id)?;
            if temporaries.len() != 1 || by_ref.contains(&operand_id) {
                return None;
            }
            let span = Self::span(method, &temporaries[0], step_def)?;
            if span.later.block != step_def.block || span.later.index != step_def.index {
                return None;
            }
            if span.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id_of(target) == Some(self_id))
            }) {
                return None;
            }
            value = temporaries[0].value();
        }
        None
    }

    fn root(
        facts: &AccessPathFacts,
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            let Some(local_id) = local_id_of(&current) else {
                break;
            };
            let Some(mut definition) = facts.try_pure_definition(local_id) else {
                break;
            };
            loop {
                let operand = match &definition.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "sign_extend" | "int_convert") =>
                    {
                        Some(operand.clone())
                    }
                    _ => None,
                };
                let Some(operand) = operand else {
                    break;
                };
                definition = operand;
            }
            if !matches!(
                definition.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                break;
            }
            current = definition;
        }
        current
    }

    fn quiet(
        span: &PairSpan,
        k: i32,
        i: i32,
        basis: Option<&Arc<SemanticExpression>>,
        facts: &AccessPathFacts,
    ) -> bool {
        for statement in &span.statements {
            let mentions_ki = SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expr| matches!(local_id_of(expr), Some(id) if id == k || id == i));
            let rewrites_basis = basis.is_some_and(|b| {
                local_id_of(b).is_some_and(|based| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if local_id_of(target) == Some(based))
                })
            });
            if mentions_ki || rewrites_basis || (span.guarded && !Self::throwless(statement, facts))
            {
                return false;
            }
        }
        !span.guarded || Self::throwless(&span.later.statement, facts)
    }

    fn throwless(statement: &SemanticStatement, _facts: &AccessPathFacts) -> bool {
        match &statement.kind {
            SemanticStatementKind::Branch { .. } => true,
            SemanticStatementKind::Assign { target, value } => {
                matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && AccessPathFacts::is_loose_pure(value, 0)
            }
            _ => false,
        }
    }

    fn shifted(expression: &Arc<SemanticExpression>, delta: i64) -> Arc<SemanticExpression> {
        let mut inner = expression.clone();
        let mut total = delta;
        let mut matched = false;
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+" | "-")
            && let Some(constant) = AccessPathFacts::try_integer(right)
        {
            inner = left.clone();
            matched = true;
            total = delta.wrapping_add(if operator.as_ref() == "+" {
                constant
            } else {
                constant.wrapping_neg()
            });
        }
        if !matched && delta == 0 {
            return expression.clone();
        }
        match total {
            0 => inner,
            t if t > 0 => binary_arc(
                "+",
                inner.clone(),
                Self::constant(t, inner.ty.clone(), &inner.evidence),
                inner.ty.clone(),
                &inner.evidence.clone(),
            ),
            t => binary_arc(
                "-",
                inner.clone(),
                Self::constant(t.wrapping_neg(), inner.ty.clone(), &inner.evidence),
                inner.ty.clone(),
                &inner.evidence.clone(),
            ),
        }
    }

    fn span(
        method: &SemanticMethod,
        one: &CursorDefinition,
        two: &CursorDefinition,
    ) -> Option<PairSpan> {
        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let opaque = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        });
        let mut predecessors: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            let mut targets = Self::successors(block);
            targets.extend(block.exception_successors.iter().copied());
            targets.sort_unstable();
            targets.dedup();
            for target in targets {
                *predecessors.entry(target).or_insert(0) += 1;
            }
        }

        fn walk(
            blocks: &IndexMap<i32, &SemanticBlock>,
            method: &SemanticMethod,
            opaque: bool,
            predecessors: &HashMap<i32, i32>,
            from: &CursorDefinition,
            to: &CursorDefinition,
        ) -> Option<PairSpan> {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut block: &SemanticBlock = blocks.get(&from.block)?;
            let mut guarded = !block.exception_successors.is_empty();
            let mut index = from.index + 1;
            for _hops in 0..=8 {
                if block.id == to.block && index <= to.index {
                    let start = index.max(0) as usize;
                    let end = to.index.max(0) as usize;
                    statements.extend(
                        block.statements
                            [start.min(block.statements.len())..end.min(block.statements.len())]
                            .iter()
                            .cloned(),
                    );
                    return Some(PairSpan {
                        statements,
                        later: to.clone(),
                        guarded,
                    });
                }
                let start = (index.max(0) as usize).min(block.statements.len());
                statements.extend(block.statements[start..].iter().cloned());
                if opaque {
                    return None;
                }
                let Some(last) = block.statements.last() else {
                    return None;
                };
                let SemanticStatementKind::Branch { target_block: next } = &last.kind else {
                    return None;
                };
                let next = *next;
                if next == from.block
                    || next == method.entry_block_id
                    || predecessors.get(&next).copied().unwrap_or(0) != 1
                {
                    return None;
                }
                block = blocks.get(&next)?;
                guarded |= !block.exception_successors.is_empty();
                index = 0;
            }
            None
        }

        walk(&blocks, method, opaque, &predecessors, one, two)
            .or_else(|| walk(&blocks, method, opaque, &predecessors, two, one))
    }
}

impl AccessPathFolding {
    /// 游标换元：强度削减的逆，不看循环形状。
    pub fn substitute_cursors(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> AccessPathFoldingResult {
        let Some(lookup) = lookup else {
            return AccessPathFoldingResult { method, folded: 0 };
        };
        let mut rejected: HashSet<i32> = HashSet::new();
        loop {
            let mut substitution =
                CursorSubstitution::new(method.clone(), lookup.clone(), rejected.clone());
            // C# try/catch：换元出错原样退回（Rust 以 catch_unwind 镜像）。
            let rewritten =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| substitution.run()))
                {
                    Ok(rewritten) => rewritten,
                    Err(payload) => {
                        let message = if let Some(text) = payload.downcast_ref::<&str>() {
                            (*text).to_string()
                        } else if let Some(text) = payload.downcast_ref::<String>() {
                            text.clone()
                        } else {
                            "panic".to_string()
                        };
                        eprintln!("[cursor] {}\texception\tpanic: {}", method.method, message);
                        return AccessPathFoldingResult { method, folded: 0 };
                    }
                };
            if substitution.substituted() == 0 {
                return AccessPathFoldingResult { method, folded: 0 };
            }

            let folded_result =
                AccessPathFolding::apply(rewritten, Some(lookup.clone()), false, None, true, true);
            let unresolved = substitution.unresolved(&folded_result.method);
            if CursorSubstitution::tracing() {
                let mut unresolved_list: Vec<i32> = unresolved.iter().copied().collect();
                unresolved_list.sort_unstable();
                eprintln!(
                    "[cursor] {}\tsubstituted={}\tunresolved={}",
                    method.method,
                    substitution.substituted(),
                    unresolved_list
                        .iter()
                        .map(|i| i.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                );
                if !unresolved.is_empty() {
                    let mut resolver = AccessPathResolver::new(
                        lookup.clone(),
                        Some(method.method.declaring_type.clone()),
                    );
                    AccessPathFolding::census(&folded_result.method, &mut resolver);
                }
            }
            if unresolved.is_empty() {
                let merged = substitution.merge_lockstep_indexes(folded_result.method);
                return AccessPathFoldingResult {
                    method: merged,
                    folded: substitution.substituted() + folded_result.folded,
                };
            }
            if unresolved.is_subset(&rejected) {
                return AccessPathFoldingResult { method, folded: 0 };
            }
            rejected.extend(unresolved.iter().copied());
        }
    }
}
