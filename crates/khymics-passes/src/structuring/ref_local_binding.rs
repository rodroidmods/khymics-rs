//! Port of `Khymics.Decompiler/Structuring/RefLocalBinding.cs` (728 lines):
//! 按引用返回的调用（签名的返回类型带 byref：<c>ref T NextNode { get; }</c>、<c>ref T this[int i]</c>、<c>ref T ElementAt(int)</c>）
//! 在机器码里交回一枚地址，经它读、经它写。C# 里这次调用是一个变量引用（ECMA-334 §9.7）：绑到 ref 局部
//! <c>ref T x = ref M();</c> 之后 x 就是那处存储——读是 <c>x</c>、写是 <c>x = v</c>、取字段是 <c>x.f</c>、再交出去是 <c>ref x</c>；
//! 只用一次的直接写在调用上（<c>item.NextNode = root</c>）。
//!
//! 结构化的最后一步、局部的声明都放好之后才做：此前各趟一直按「一枚地址，加经它的访存」对待这颗局部，那才是精确的语义
//! ——经 ref 的写不是对局部的赋值，按局部做的死写消除、复写传播不能碰它。这里把每一处出现都说得清的换成 C# 的写法：
//! 局部只在绑定处赋过一次值，其余出现都落在绑定所在块的后面，而且每一处都是整颗读 / 整颗写 / 取字段 / 按引用实参 / 按引用返回之一。
//! 有一处说不清（地址运算、判空、存到别处、被 lambda 捕获）就整颗不动。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ByRefDirection, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExprMap, SemanticExpressionWalk as CoreWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn make_block_evidence(
    items: Vec<StructuredStatement>,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `internal static class RefLocalBinding`。
pub struct RefLocalBinding;

impl RefLocalBinding {
    pub const RULE: &str = "local.byref";

    /// <summary>这颗局部是 ref 局部：类型写的是被引用的那个类型，声明处写 <c>ref T x = ref …</c>。</summary>
    pub fn is_ref_local(local: &SemanticExpression) -> bool {
        matches!(local.kind, SemanticExpressionKind::Local { .. })
            && local
                .evidence
                .items()
                .iter()
                .any(|item| item.rule_id.as_ref() == Self::RULE)
    }

    /// <summary>按引用返回的调用：有解析出来的方法，返回类型带可写 byref（非 ref readonly / in）、引的类型已知。</summary>
    pub fn is_by_ref_call(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if let SemanticExpressionKind::Call {
            method: Some(_), ..
        } = &expression.kind
            && let TypeConstraint::ManagedByRef {
                ty: Some(referent),
                direction,
                ..
            } = &expression.ty
            && *direction != ByRefDirection::In
        {
            return Some((Arc::new(expression.clone()), referent.clone()));
        }
        None
    }

    pub fn apply(
        body: &StructuredStatement,
        return_type: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> StructuredStatement {
        let mut scan = Scan {
            candidates: HashMap::new(),
            active: HashSet::new(),
            return_type: return_type.clone(),
            lookup,
            context: context.clone(),
        };
        scan.collect(body);
        if scan.candidates.is_empty() {
            return body.clone();
        }
        scan.visit_block(body);
        let bound: HashMap<i32, Candidate> = scan
            .candidates
            .into_iter()
            .filter(|(_, candidate)| !candidate.rejected)
            .map(|(id, candidate)| (id, candidate))
            .collect();
        if bound.is_empty() {
            return body.clone();
        }
        let captured = StructuredLiveness::collect_captured(body);
        let rewriter = Rewriter {
            bound,
            return_type: return_type.clone(),
            captured,
        };
        rewriter.block(body)
    }
}

struct Candidate {
    local: Arc<SemanticExpression>,
    call: Arc<SemanticExpression>,
    referent: TypeKey,
    /// <summary>被引用的类型（C# 视角下这颗局部的类型）。</summary>
    ty: TypeConstraint,
    /// <summary>被引用的变量占几个字节；类型形参说不出（泛型代码只能整颗读写它）。</summary>
    width: Option<i32>,
    rejected: bool,
    assignments: i32,
    uses: i32,
}

impl Candidate {
    fn bound(&self) -> Arc<SemanticExpression> {
        let mut bound = (*self.local).clone();
        bound.ty = self.ty.clone();
        bound.evidence = bound.evidence.union(&EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            RefLocalBinding::RULE,
            self.referent.full_name(),
        )]));
        Arc::new(bound)
    }

    fn variable(&self) -> Arc<SemanticExpression> {
        let mut variable = (*self.call).clone();
        variable.ty = self.ty.clone();
        Arc::new(variable)
    }
}

struct Scan<'a> {
    candidates: HashMap<i32, Candidate>,
    active: HashSet<i32>,
    return_type: TypeConstraint,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    context: TypeKey,
}

impl Scan<'_> {
    /// <summary>找绑定：<c>L = 按引用返回的调用</c>，并数每颗局部被赋值几次。</summary>
    fn collect(&mut self, body: &StructuredStatement) {
        let mut assigned: HashMap<i32, i32> = HashMap::new();
        let mut declared: HashSet<i32> = HashSet::new();
        Self::declared(body, &mut declared);
        for statement in StructuredExpressionWalk::semantics(body) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let Some(target_id) = local_id(target) else {
                continue;
            };
            *assigned.entry(target_id).or_insert(0) += 1;
            if !self.candidates.contains_key(&target_id)
                && let Some((_call, referent)) = RefLocalBinding::is_by_ref_call(value)
                && let Some(ty) = self.referenced(&referent)
            {
                let width = self.width_of(&referent, &ty);
                // NOTE(port): C# 的 `candidate.Call` 与绑定值是同一对象（ReferenceEquals）；
                // 这里存绑定值（`value`）的 Arc 本身，`semantics()` 走出的语句与原树共享同一表达式 Arc，
                // 故后续 `Arc::ptr_eq` 比较与 C# 的 ReferenceEquals 等价。
                self.candidates.insert(
                    target_id,
                    Candidate {
                        local: target.clone(),
                        call: value.clone(),
                        referent,
                        ty,
                        width,
                        rejected: false,
                        assignments: 0,
                        uses: 0,
                    },
                );
            }
        }
        for candidate in self.candidates.values_mut() {
            candidate.assignments = *assigned
                .get(&local_id(&candidate.local).unwrap_or(i32::MIN))
                .unwrap_or(&0);
            // 赋过不止一次（别的路上另有定义、补的占位声明）、由语句自己声明（foreach / using / catch），都不是一次绑定到底的 ref 局部。
            let id = local_id(&candidate.local).unwrap_or(i32::MIN);
            candidate.rejected = candidate.assignments != 1 || declared.contains(&id);
        }
    }

    fn declared(statement: &StructuredStatement, declared: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for inner in statements.iter() {
                    Self::declared(inner, declared);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::declared(then, declared);
                if let Some(otherwise) = otherwise {
                    Self::declared(otherwise, declared);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::declared(body, declared);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                // for 的初值 / 步进里绑的局部不在块里，声明形状不同：不认。
                if let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                    && let Some(id) = local_id(target)
                {
                    declared.insert(id);
                }
                for extra in extra_initializers.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let Some(id) = local_id(target)
                    {
                        declared.insert(id);
                    }
                }
                if let SemanticStatementKind::Assign { target, .. } = &iterator.kind
                    && let Some(id) = local_id(target)
                {
                    declared.insert(id);
                }
                for extra in extra_iterators.iter() {
                    if let SemanticStatementKind::Assign { target, .. } = &extra.kind
                        && let Some(id) = local_id(target)
                    {
                        declared.insert(id);
                    }
                }
                Self::declared(body, declared);
            }
            StructuredStatement::ForEach { item, body, .. } => {
                if let Some(item) = item
                    && let Some(id) = local_id(item)
                {
                    declared.insert(id);
                }
                Self::declared(body, declared);
            }
            StructuredStatement::Using { resource, body, .. } => {
                if let Some(id) = local_id(resource) {
                    declared.insert(id);
                }
                Self::declared(body, declared);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = arm {
                        Self::declared(body, declared);
                    }
                }
                Self::declared(default, declared);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(caught) = exception
                    && let Some(id) = local_id(caught)
                {
                    declared.insert(id);
                }
                Self::declared(body, declared);
                Self::declared(handler, declared);
                for clause in catches.iter() {
                    if let Some(clause_ex) = &clause.exception
                        && let Some(id) = local_id(clause_ex)
                    {
                        declared.insert(id);
                    }
                    Self::declared(&clause.body, declared);
                }
                if let Some(fin) = finally {
                    Self::declared(fin, declared);
                }
            }
            _ => {}
        }
    }

    /// <summary>被引用类型的约束：基元落成标量，值类型 / 引用类型问 metadata；类型形参按引用写（发射只要名字）。</summary>
    fn referenced(&self, referent: &TypeKey) -> Option<TypeConstraint> {
        if referent.name.is_empty() {
            return None;
        }
        let is_value = self
            .lookup
            .and_then(|lookup| lookup.is_value_type(referent, Some(&self.context)));
        Some(if is_value == Some(true) {
            ManagedArrayType::value_constraint_of(referent, &EvidenceSet::empty())
        } else {
            ManagedArrayType::constraint_of(referent, &EvidenceSet::empty())
        })
    }

    fn width_of(&self, referent: &TypeKey, ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: bits, .. } => Some((*bits / 8).max(1)),
            TypeConstraint::Float { width: bits, .. } => Some(bits / 8),
            TypeConstraint::ManagedValue { .. } => self
                .lookup
                .and_then(|lookup| lookup.unboxed_instance_size(referent, Some(&self.context))),
            _ if ManagedArrayType::is_array_key(referent) => Some(8),
            // 说得出是引用类型的 8 字节；说不出的（类型形参）没有宽度可对。
            _ => {
                if self
                    .lookup
                    .and_then(|lookup| lookup.is_value_type(referent, Some(&self.context)))
                    == Some(false)
                {
                    Some(8)
                } else {
                    None
                }
            }
        }
    }

    fn visit_block(&mut self, block: &StructuredStatement) {
        let items = block_items(block);
        let mut opened: Vec<i32> = Vec::new();
        let mut has_later_label = vec![false; items.len()];
        let mut seen_label = false;
        for i in (0..items.len()).rev() {
            has_later_label[i] = seen_label;
            if matches!(items[i], StructuredStatement::Label { .. })
                || StructuredLabels::contains_label(&items[i])
            {
                seen_label = true;
            }
        }
        for (index, statement) in items.iter().enumerate() {
            let binding = match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => local_id(target).and_then(|id| {
                    self.candidates
                        .get(&id)
                        .filter(|candidate| {
                            !candidate.rejected && Arc::ptr_eq(value, &candidate.call)
                        })
                        .map(|_| (id, value.clone()))
                }),
                _ => None,
            };
            if let Some((target_id, value)) = binding {
                // 若绑定之后同块或其子块里存在可被 goto 跳入的标签，C# 不允许 goto 跳过 ref 局部声明（CS0159/CS8174）。
                if has_later_label[index] {
                    if let Some(candidate) = self.candidates.get_mut(&target_id) {
                        candidate.rejected = true;
                    }
                    self.check_expression(Some(&value));
                    continue;
                }
                // 调用自己的实参里不会有它（还没绑）；有的话按出了作用域算。
                self.check_expression(Some(&value));
                self.active.insert(target_id);
                opened.push(target_id);
                continue;
            }
            self.visit(statement);
        }
        for id in opened {
            self.active.remove(&id);
        }
    }

    fn visit(&mut self, statement: &StructuredStatement) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => self.check_statement(statement),
            StructuredStatement::Block { .. } => self.visit_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.check_expression(Some(condition));
                self.visit_block(then);
                if let Some(otherwise) = otherwise {
                    self.visit_block(otherwise);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.check_expression(Some(condition));
                self.visit_block(body);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.visit_block(body);
                self.check_expression(Some(condition));
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                self.check_statement(initializer);
                for extra in extra_initializers.iter() {
                    self.check_statement(extra);
                }
                self.check_expression(Some(condition));
                self.check_statement(iterator);
                for extra in extra_iterators.iter() {
                    self.check_statement(extra);
                }
                self.visit_block(body);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                self.check_expression(Some(collection));
                self.visit_block(body);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                self.check_expression(Some(initializer));
                self.visit_block(body);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.check_expression(Some(selector));
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, body, .. } = arm {
                        for m in matches.iter() {
                            let m_arc = Arc::new(m.clone());
                            self.check_expression(Some(&m_arc));
                        }
                        self.visit_block(body);
                    }
                }
                self.visit_block(default);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                self.visit_block(body);
                self.visit_block(handler);
                for clause in catches.iter() {
                    if let Some(filter) = &clause.filter {
                        self.check_expression(Some(filter));
                    }
                    self.visit_block(&clause.body);
                }
                if let Some(fin) = finally {
                    self.visit_block(fin);
                }
            }
            _ => {}
        }
    }

    fn check_statement(&mut self, statement: &SemanticStatement) {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "store.unknown"
                && arguments.len() >= 2
                && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. }) =>
            {
                let value = arguments[0].clone();
                let address = Arc::new(arguments[1].clone());
                if let Some(id) = self.whole(&address, &arguments[2..], *access_width) {
                    if let Some(candidate) = self.candidates.get_mut(&id) {
                        candidate.uses += 1;
                    }
                    let value_arc = Arc::new(value);
                    self.check_expression(Some(&value_arc));
                    return;
                }
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } if matches!(returned.kind, SemanticExpressionKind::Local { .. }) => {
                if let Some(id) = local_id(returned)
                    && let Some(candidate_id) = self.live(id)
                    && self.returns(candidate_id)
                {
                    if let Some(candidate) = self.candidates.get_mut(&candidate_id) {
                        candidate.uses += 1;
                    }
                    return;
                }
            }
            _ => {}
        }
        for root in CoreWalk::roots(statement) {
            self.check_expression(Some(&root));
        }
    }

    fn check_expression(&mut self, expression: Option<&Arc<SemanticExpression>>) {
        let Some(expression) = expression else {
            return;
        };
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                // 裸出现：地址被拿去算、比、存。
                if let Some(candidate) = self.candidates.get_mut(id) {
                    candidate.rejected = true;
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.unknown"
                && !arguments.is_empty()
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) =>
            {
                let address = Arc::new(arguments[0].clone());
                if let Some(id) = self.whole(&address, &arguments[1..], *access_width) {
                    if let Some(candidate) = self.candidates.get_mut(&id) {
                        candidate.uses += 1;
                    }
                    return;
                }
                for child in CoreWalk::children(expression) {
                    self.check_expression(Some(&child));
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if matches!(receiver.kind, SemanticExpressionKind::Local { .. }) => {
                let receiver_id = local_id(receiver).unwrap_or(i32::MIN);
                let live_owner = self.live(receiver_id).filter(|candidate_id| {
                    self.candidates.get(candidate_id).is_some_and(|candidate| {
                        matches!(candidate.ty, TypeConstraint::ManagedValue { .. })
                    })
                });
                if let Some(owner_id) = live_owner
                    && TypeKey::same_definition(
                        &key.declaring_type,
                        &self.candidates[&owner_id].referent,
                    )
                {
                    if let Some(candidate) = self.candidates.get_mut(&owner_id) {
                        candidate.uses += 1;
                    }
                    return;
                }
                for child in CoreWalk::children(expression) {
                    self.check_expression(Some(&child));
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                // ref 局部不能被 lambda 捕获（CS8175）。
                for inner in CoreWalk::all(Some(expression)) {
                    if let Some(id) = local_id(&inner)
                        && let Some(candidate) = self.candidates.get_mut(&id)
                    {
                        candidate.rejected = true;
                    }
                }
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                parameter_types,
                structure_return,
                hidden_method_info,
                ..
            } => {
                // 被引用的是值类型时，在它上面调它自己的实例方法就是 x.M()（this 是那处存储的地址）。
                let mut invoked: Option<i32> = None;
                if let Some(receiver) = receiver
                    && matches!(receiver.kind, SemanticExpressionKind::Local { .. })
                    && let Some(method) = method
                {
                    let receiver_id = local_id(receiver).unwrap_or(i32::MIN);
                    if let Some(candidate_id) = self.live(receiver_id).filter(|candidate_id| {
                        self.candidates.get(candidate_id).is_some_and(|candidate| {
                            matches!(candidate.ty, TypeConstraint::ManagedValue { .. })
                        })
                    }) && TypeKey::same_definition(
                        &method.declaring_type,
                        &self.candidates[&candidate_id].referent,
                    ) {
                        invoked = Some(candidate_id);
                    }
                }
                if let Some(invoked_id) = invoked {
                    if let Some(candidate) = self.candidates.get_mut(&invoked_id) {
                        candidate.uses += 1;
                    }
                } else {
                    self.check_expression(receiver.as_ref());
                }
                self.check_expression(structure_return.as_ref());
                self.check_expression(hidden_method_info.as_ref());
                for (index, argument) in arguments.iter().enumerate() {
                    let mut passed: Option<i32> = None;
                    if matches!(argument.kind, SemanticExpressionKind::Local { .. }) {
                        let argument_id = local_id(argument).unwrap_or(i32::MIN);
                        if let Some(candidate_id) = self.live(argument_id)
                            && !parameter_types.is_empty()
                            && index < parameter_types.len()
                            && let TypeConstraint::ManagedByRef {
                                ty: Some(wanted), ..
                            } = &parameter_types[index]
                            && TypeKey::same_definition(
                                wanted,
                                &self.candidates[&candidate_id].referent,
                            )
                        {
                            passed = Some(candidate_id);
                        }
                    }
                    if let Some(passed_id) = passed {
                        if let Some(candidate) = self.candidates.get_mut(&passed_id) {
                            candidate.uses += 1;
                        }
                        continue;
                    }
                    let argument_arc = Arc::new(argument.clone());
                    self.check_expression(Some(&argument_arc));
                }
            }
            _ => {
                for child in CoreWalk::children(expression) {
                    self.check_expression(Some(&child));
                }
            }
        }
    }

    /// <summary>还在作用域里（绑定所在块、绑定之后）的候选；出了作用域的出现就此否掉。</summary>
    fn live(&mut self, id: i32) -> Option<i32> {
        let Some(candidate) = self.candidates.get(&id) else {
            return None;
        };
        if candidate.rejected {
            return None;
        }
        if !self.active.contains(&id) {
            if let Some(candidate) = self.candidates.get_mut(&id) {
                candidate.rejected = true;
            }
            return None;
        }
        Some(id)
    }

    /// <summary>零位移、宽度正是被引用变量那么宽的访存：对它本身的读写。</summary>
    fn whole(
        &mut self,
        address: &Arc<SemanticExpression>,
        rest: &[SemanticExpression],
        access_width: i32,
    ) -> Option<i32> {
        let zero_offset = rest.is_empty()
            || (rest.len() == 1
                && SemanticConstants::try_int64(&Arc::new(rest[0].clone())) == Some(0));
        if !zero_offset {
            return None;
        }
        let id = self.live(local_id(address)?)?;
        let candidate = &self.candidates[&id];
        match candidate.width {
            None => Some(id),
            Some(width) if access_width == width => Some(id),
            Some(_)
                if access_width == 0
                    && matches!(candidate.ty, TypeConstraint::ManagedReference { .. }) =>
            {
                Some(id)
            }
            _ => None,
        }
    }

    fn returns(&self, candidate_id: i32) -> bool {
        let TypeConstraint::ManagedByRef {
            ty: Some(returned), ..
        } = &self.return_type
        else {
            return false;
        };
        TypeKey::same_definition(returned, &self.candidates[&candidate_id].referent)
    }
}

struct Rewriter {
    bound: HashMap<i32, Candidate>,
    return_type: TypeConstraint,
    captured: HashSet<i32>,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let items = block_items(block);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(items.len());
        let mut index = 0usize;
        while index < items.len() {
            let statement = &items[index];
            // 只用一次、就在下一句、而且是那一句最先求值的东西：直接写在调用上（求值次序不变：先调用，再算别的）。
            if let Some(single_id) = self.binding(statement)
                && self.bound[&single_id].uses == 1
                && index + 1 < items.len()
                && let StructuredStatement::Semantic {
                    statement: next,
                    evidence,
                } = &items[index + 1]
                && let Some(direct) = self.direct(next, single_id)
            {
                output.push(StructuredStatement::Semantic {
                    statement: direct,
                    evidence: evidence.clone(),
                });
                index += 2;
                continue;
            }
            output.push(self.statement(statement));
            index += 1;
        }
        make_block_evidence(output, block.evidence().clone())
    }

    fn binding(&self, statement: &StructuredStatement) -> Option<i32> {
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
            && let Some(id) = local_id(target)
            && let Some(candidate) = self.bound.get(&id)
            && Arc::ptr_eq(value, &candidate.call)
        {
            return Some(id);
        }
        None
    }

    /// <summary>
    /// 紧跟绑定的那一句只用了这颗局部一次时，换成直接写在调用上的写法；不是这几种（调用不是这一句最先求值的）就为 null。
    /// <c>M() = v</c>：C# 先求出左边的变量引用再算右边（ECMA-334 §12.21.2），和「先调用、再算 v、再写」同序。
    /// </summary>
    fn direct(
        &self,
        statement: &SemanticStatement,
        candidate_id: i32,
    ) -> Option<SemanticStatement> {
        let candidate = &self.bound[&candidate_id];
        let is_local = |expression: &SemanticExpression| local_id(expression) == Some(candidate_id);
        let mentions = |expression: &Arc<SemanticExpression>| {
            CoreWalk::all(Some(expression))
                .iter()
                .any(|node| is_local(node))
        };
        let loads = |expression: &SemanticExpression| {
            matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "load.unknown" && !arguments.is_empty() && is_local(&arguments[0]))
        };
        let direct: Option<SemanticStatement> = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "store.unknown"
                && arguments.len() >= 2
                && is_local(&arguments[1])
                && !mentions(&Arc::new(arguments[0].clone())) =>
            {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: candidate.variable(),
                        value: Arc::new(arguments[0].clone()),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Assign { target, value }
                if loads(value) && self.evaluates_nothing(target, &candidate.call) =>
            {
                let mut updated = statement.clone();
                if let SemanticStatementKind::Assign { value, .. } = &mut updated.kind {
                    *value = candidate.variable();
                }
                Some(updated)
            }
            SemanticStatementKind::Return { value: Some(value) } if loads(value) => {
                let mut updated = statement.clone();
                if let SemanticStatementKind::Return { value, .. } = &mut updated.kind {
                    *value = Some(candidate.variable());
                }
                Some(updated)
            }
            SemanticStatementKind::Return { value: Some(value) }
                if is_local(value)
                    && matches!(self.return_type, TypeConstraint::ManagedByRef { .. }) =>
            {
                let mut updated = statement.clone();
                if let SemanticStatementKind::Return { value, .. } = &mut updated.kind {
                    *value = Some(candidate.call.clone());
                }
                Some(updated)
            }
            _ => None,
        };
        // 这一句里别的 ref 局部照常改写。
        direct.map(|direct| {
            CoreExprMap::map_statement(&direct, &|node: Arc<SemanticExpression>| self.leaf(node))
        })
    }

    /// <summary>
    /// 赋值目标求值时不读内存、不调用，且不会被 <paramref name="call"/> 改写接收者变量：见 C# 注释。
    /// </summary>
    fn evaluates_nothing(
        &self,
        target: &Arc<SemanticExpression>,
        call: &Arc<SemanticExpression>,
    ) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => match &receiver.kind {
                SemanticExpressionKind::Parameter { index: -1, .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedReference { .. }) =>
                {
                    true
                }
                SemanticExpressionKind::Local { id, .. } => {
                    !self.captured.contains(id)
                        && !StructuredLocalWrites::writes_expression(call, *id)
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    let call_statement = SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: call.clone(),
                        },
                        evidence: call.evidence.clone(),
                    };
                    !StructuredLocalWrites::writes_statement_same(
                        &call_statement,
                        &|node: &SemanticExpression| matches!(&node.kind, SemanticExpressionKind::Parameter { index: p, .. } if p == index),
                    )
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: self.semantic(statement),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: self.expression(condition),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: self.expression(condition),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
                condition: self.expression(condition),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                // NOTE(port): C# 以 `Semantic(...) as Assign ?? 原语句` 兜底；Rust 里保持
                // `semantic` 改写后的语句，仅当它仍是 Assign 时才替换（形状与 C# 兜底一致）。
                initializer: self.as_assign_or(&self.semantic(initializer), initializer),
                extra_initializers: Arc::from(
                    extra_initializers
                        .iter()
                        .map(|extra| self.as_assign_or(&self.semantic(extra), extra))
                        .collect::<Vec<_>>(),
                ),
                condition: self.expression(condition),
                iterator: self.as_assign_or(&self.semantic(iterator), iterator),
                extra_iterators: Arc::from(
                    extra_iterators
                        .iter()
                        .map(|extra| self.as_assign_or(&self.semantic(extra), extra))
                        .collect::<Vec<_>>(),
                ),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: self.expression(collection),
                body: Box::new(self.block(body)),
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
                initializer: self.expression(initializer),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: self.expression(selector),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|arm| match arm {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: arm_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|m| {
                                            let m_arc = Arc::new(m.clone());
                                            (*self.expression(&m_arc)).clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(self.block(body)),
                                evidence: arm_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
                evidence: evidence.clone(),
            },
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
            } => StructuredStatement::Try {
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: Arc::from(
                    catches
                        .iter()
                        .map(|clause| CatchClause {
                            body: Box::new(self.block(&clause.body)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.as_ref().map(|filter| self.expression(filter)),
                        })
                        .collect::<Vec<_>>(),
                ),
                finally: finally.as_ref().map(|fin| Box::new(self.block(fin))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn as_assign_or(
        &self,
        rewritten: &SemanticStatement,
        original: &SemanticStatement,
    ) -> SemanticStatement {
        if matches!(rewritten.kind, SemanticStatementKind::Assign { .. }) {
            rewritten.clone()
        } else {
            original.clone()
        }
    }

    fn semantic(&self, statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if local_id(target).is_some_and(|id| {
                    self.bound
                        .get(&id)
                        .is_some_and(|binding| Arc::ptr_eq(value, &binding.call))
                }) =>
            {
                let binding = &self.bound[&local_id(target).unwrap()];
                let mut variable = (*binding.variable()).clone();
                if let SemanticExpressionKind::Call {
                    arguments,
                    receiver,
                    ..
                } = &binding.call.kind
                {
                    let new_arguments: Vec<SemanticExpression> = arguments
                        .iter()
                        .map(|argument| {
                            let argument_arc = Arc::new(argument.clone());
                            (*self.expression(&argument_arc)).clone()
                        })
                        .collect();
                    let new_receiver = receiver.as_ref().map(|receiver| self.expression(receiver));
                    if let SemanticExpressionKind::Call {
                        arguments: variable_arguments,
                        receiver: variable_receiver,
                        ..
                    } = &mut variable.kind
                    {
                        *variable_arguments = Arc::from(new_arguments);
                        *variable_receiver = new_receiver;
                    }
                }
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: binding.bound(),
                        value: Arc::new(variable),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "store.unknown"
                && arguments.len() >= 2
                && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. })
                && local_id(&arguments[1]).is_some_and(|id| self.bound.contains_key(&id)) =>
            {
                let written = &self.bound[&local_id(&arguments[1]).unwrap()];
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: written.bound(),
                        value: self.expression(&Arc::new(arguments[0].clone())),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } if local_id(returned).is_some_and(|id| self.bound.contains_key(&id))
                && matches!(self.return_type, TypeConstraint::ManagedByRef { .. }) =>
            {
                let forwarded = &self.bound[&local_id(returned).unwrap()];
                SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(forwarded.bound()),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            _ => CoreExprMap::map_statement(statement, &|node: Arc<SemanticExpression>| {
                self.leaf(node)
            }),
        }
    }

    fn expression(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        CoreExprMap::map(expression.clone(), &|node: Arc<SemanticExpression>| {
            self.leaf(node)
        })
    }

    /// <summary>自底向上：整颗读换成局部本身，其余位置（字段的接收者、按引用实参）上的局部换成 ref 局部。</summary>
    fn leaf(&self, expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown"
                && !arguments.is_empty()
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) =>
            {
                if let Some(id) = local_id(&arguments[0])
                    && let Some(read) = self.bound.get(&id)
                {
                    return read.bound();
                }
                expression
            }
            SemanticExpressionKind::Local { .. } => {
                if let Some(id) = local_id(&expression)
                    && let Some(candidate) = self.bound.get(&id)
                    && !RefLocalBinding::is_ref_local(&expression)
                {
                    return candidate.bound();
                }
                expression
            }
            _ => expression,
        }
    }
}
