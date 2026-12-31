//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFacts.cs`.
//!
//! 一个方法里访问路径分析要用的局部事实：每个局部被写了几次、写一次的纯算术定义、
//! 哪些局部 / 形参被重新赋过值，以及哪些局部的定义来自运行时 intrinsic（其上的类型只是
//! 软约束，不能当托管对象基址）。
//!
//! NOTE(port): 构造签名 `new(&SemanticMethod, Option<Arc<dyn IInstanceFieldLookup>>)` ——
//! C# 的 `IInstanceFieldLookup?` 是 GC 引用，Rust 须持有所有权，收成 `Arc<dyn …>`
//! （调用点已按此接线）。`OuterDefinitions` 走 `with_outer_definitions`。
//! `WritebackFolding.AddressWriteback` 等常量本地字面量承担。

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::caught_exception_load_folding::CAUGHT_EXCEPTION_NAME;
use super::definition_coverage::DefinitionCoverage;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::reaching_definitions::ReachingDefinitions;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{AbiTypeKeys, IInstanceFieldLookup};
use super::semantic_value_stability::SemanticValueStability;

type AssignmentsByLocal = IndexMap<i32, Vec<(i32, i32, Arc<SemanticExpression>)>>;

const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";
const STORE_WRITEBACK: &str = "arm64.store_writeback";

/// 一个方法里访问路径分析要用的局部事实。
pub struct AccessPathFacts {
    assign_counts: IndexMap<i32, i32>,
    single: IndexMap<i32, Arc<SemanticExpression>>,
    agreed_pure: IndexMap<i32, Arc<SemanticExpression>>,
    pinned_array_bases: IndexMap<i32, (Arc<SemanticExpression>, i64)>,
    interior_array_data_locals: HashSet<i32>,
    zero_low32_locals: HashSet<i32>,
    intrinsic_defined: HashSet<i32>,
    assigned_parameters: HashSet<i32>,
    method: SemanticMethod,
    outer_definitions: Option<IndexMap<i32, Arc<SemanticExpression>>>,
    array_rank_witnesses: RefCell<Option<Arc<IndexMap<i32, i32>>>>,
    reaching: ReachingDefinitions,
    uncovered: HashSet<i32>,
    layout: Option<Arc<dyn IInstanceFieldLookup>>,
    /// C# `_stability ??= new SemanticValueStability(_method)` 懒缓存。
    stability: RefCell<Option<SemanticValueStability>>,
}

impl AccessPathFacts {
    pub fn new(method: &SemanticMethod, layout: Option<Arc<dyn IInstanceFieldLookup>>) -> Self {
        Self::with_outer_definitions(method, layout, None)
    }

    pub fn with_outer_definitions(
        method: &SemanticMethod,
        layout: Option<Arc<dyn IInstanceFieldLookup>>,
        outer_definitions: Option<IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Self {
        let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut single: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut intrinsic_defined: HashSet<i32> = HashSet::new();
        let mut assigned_parameters: HashSet<i32> = HashSet::new();
        let uncovered = DefinitionCoverage::uncovered(method);

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *assign_counts.entry(*id).or_insert(0) += 1;
                    single.insert(*id, value.clone());
                    // caught.exception 与 object_new(T) 产出真正的托管对象实例，不是 klass 指针那种软标签。
                    if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                        && !Self::is_trusted_intrinsic_object(value)
                    {
                        intrinsic_defined.insert(*id);
                    }
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    assigned_parameters.insert(*index);
                }
                _ => {}
            }
        }

        // 作 ref / out 实参交出去的局部，被调方会经引用改写它。按多写一次算。
        let by_ref_locals: IndexSet<i32> = SemanticDefinitions::by_ref_arguments(method, None);
        for written in by_ref_locals.iter() {
            *assign_counts.entry(*written).or_insert(0) += 1;
        }

        let assigns_by_local = Self::collect_assignments_by_local(method);
        let mut facts = Self {
            assign_counts,
            single,
            agreed_pure: IndexMap::new(),
            pinned_array_bases: IndexMap::new(),
            interior_array_data_locals: HashSet::new(),
            zero_low32_locals: HashSet::new(),
            intrinsic_defined,
            assigned_parameters,
            method: method.clone(),
            outer_definitions,
            array_rank_witnesses: RefCell::new(None),
            reaching: ReachingDefinitions::new(method),
            uncovered,
            layout,
            stability: RefCell::new(None),
        };
        facts.collect_pinned_array_bases(&assigns_by_local, &by_ref_locals);
        facts.collect_interior_array_data_locals(&assigns_by_local, &by_ref_locals);
        facts.collect_agreed_pure_definitions(&assigns_by_local, &by_ref_locals);
        let mut zero_low32: HashSet<i32> = HashSet::new();
        Self::collect_zero_low32_locals_into(
            &assigns_by_local,
            &by_ref_locals,
            &facts.uncovered,
            &mut zero_low32,
        );
        facts.zero_low32_locals = zero_low32;
        facts
    }

    /// 从 `GetLength/GetUpperBound/GetLowerBound` 与 `load(bounds, k*16)` 收集的多维数组维数证据。
    pub fn array_rank_witnesses(&self) -> Arc<IndexMap<i32, i32>> {
        if let Some(cached) = self.array_rank_witnesses.borrow().as_ref() {
            return cached.clone();
        }
        let collected = Arc::new(self.collect_array_rank_witnesses());
        *self.array_rank_witnesses.borrow_mut() = Some(collected.clone());
        collected
    }

    pub fn reaching(&self) -> &ReachingDefinitions {
        &self.reaching
    }

    pub fn single_definitions(&self) -> &IndexMap<i32, Arc<SemanticExpression>> {
        &self.single
    }

    /// 有使用没被定义覆盖的局部（非严格 SSA 下同号不同值）：它的定义不能当它的值。
    pub fn is_covered(&self, local: i32) -> bool {
        !self.uncovered.contains(&local)
    }

    pub fn is_uncovered(&self, local_id: i32) -> bool {
        self.uncovered.contains(&local_id)
    }

    /// 这个值类型按 AAPCS64 B.4 按引用传：大于 16 字节、不是 HFA 的复合类型。
    /// 布局说不清（体积查不到、类型还带类型形参）时不认。
    pub fn passed_by_reference(&self, ty: &TypeKey) -> bool {
        let Some(layout) = &self.layout else {
            return false;
        };
        AbiTypeKeys::is_fully_bound(ty)
            && layout.is_value_type(ty, Some(&self.method.method.declaring_type)) == Some(true)
            && layout
                .unboxed_instance_size(ty, Some(&self.method.method.declaring_type))
                .is_some_and(|size| size > 16)
            && !layout
                .classify(&TypeConstraint::ManagedValue {
                    ty: ty.clone(),
                    evidence: EvidenceSet::empty(),
                })
                .is_homogeneous_floating_aggregate()
    }

    /// 值类型体积 ≤ 16 字节（或布局未知），AAPCS64 下可经通用寄存器按值传参。
    pub fn is_small_value_param(&self, ty: &TypeKey) -> bool {
        !(self.layout.is_some()
            && AbiTypeKeys::is_fully_bound(ty)
            && self.layout.as_ref().is_some_and(|layout| {
                layout
                    .unboxed_instance_size(ty, Some(&self.method.method.declaring_type))
                    .is_some_and(|size| size > 16)
            }))
    }

    /// 按 metadata 字段图判断值类型布局是否随开放/完全共享泛型参数变化。
    pub fn layout_varies_with_shared(&self, ty: &TypeKey) -> bool {
        FullySharedGenericAbi::layout_varies_with_shared_lookup(
            ty,
            self.layout.as_deref(),
            Some(&self.method.method.declaring_type),
        )
    }

    /// 到达定义可交给地址求值的形状：只有常量、局部 / 形参和整数运算，没有访存与调用。
    pub fn is_loose_pure(expression: &Arc<SemanticExpression>, depth: i32) -> bool {
        depth <= 32
            && match &expression.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-" | "<<" | ">>" | "*") => {
                    Self::is_loose_pure(left, depth + 1) && Self::is_loose_pure(right, depth + 1)
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                    ) =>
                {
                    Self::is_loose_pure(operand, depth + 1)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ) && arguments.len() == 2 =>
                {
                    arguments
                        .iter()
                        .all(|argument| Self::is_loose_pure(&Arc::new(argument.clone()), depth + 1))
                }
                SemanticExpressionKind::Call {
                    display_name,
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if display_name.as_ref() == "GetLength"
                    && arguments.len() == 1
                    && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    && ManagedArrayType::is_array(&receiver.ty) =>
                {
                    Self::is_loose_pure(receiver, depth + 1)
                }
                _ => false,
            }
    }

    /// 表达式在所有运行路径上低 32 位恒为 0（如 Clang LSR 左移 32 位维护的 64 位归纳变量）。
    pub fn has_zero_low32(&self, expression: &SemanticExpression) -> bool {
        Self::expr_has_zero_low32(expression, &self.zero_low32_locals, 0)
    }

    /// 最大不动点归纳收集全方法所有低 32 位恒为 0 的局部。
    pub fn collect_zero_low32_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        let assigns_by_local = Self::collect_assignments_by_local(method);
        let by_ref_locals = SemanticDefinitions::by_ref_arguments(method, None);
        let uncovered = DefinitionCoverage::uncovered(method);
        Self::collect_zero_low32_locals_into(
            &assigns_by_local,
            &by_ref_locals,
            &uncovered,
            &mut result,
        );
        result
    }

    fn collect_zero_low32_locals_into(
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
        uncovered: &HashSet<i32>,
        zero_low32: &mut HashSet<i32>,
    ) {
        for (id, defs) in assigns_by_local.iter() {
            if !defs.is_empty()
                && !uncovered.contains(id)
                && !by_ref_locals.contains(id)
                && defs
                    .iter()
                    .any(|(_, _, value)| !Self::reads_local(value, *id))
            {
                zero_low32.insert(*id);
            }
        }

        loop {
            let mut changed = false;
            let mut removed: Vec<i32> = Vec::new();
            for id in zero_low32.iter() {
                if !assigns_by_local[id]
                    .iter()
                    .all(|(_, _, value)| Self::expr_has_zero_low32(value, zero_low32, 0))
                {
                    removed.push(*id);
                }
            }
            for id in removed {
                zero_low32.remove(&id);
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    pub fn expr_has_zero_low32(
        expression: &SemanticExpression,
        zero_low32: &HashSet<i32>,
        depth: i32,
    ) -> bool {
        if depth > 24 {
            return false;
        }

        if let Some(constant) = Self::try_integer(expression) {
            return (constant & 0xFFFF_FFFF) == 0;
        }

        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => zero_low32.contains(id),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<"
                && !matches!(expression.ty, TypeConstraint::Integer { width, .. } if width <= 32) =>
            {
                Self::try_integer(right).is_some_and(|amount| amount >= 32)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "|" | "^") => {
                Self::expr_has_zero_low32(left, zero_low32, depth + 1)
                    && Self::expr_has_zero_low32(right, zero_low32, depth + 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "&") => {
                Self::expr_has_zero_low32(left, zero_low32, depth + 1)
                    || Self::expr_has_zero_low32(right, zero_low32, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_select_name(name) && arguments.len() == 3 => {
                Self::expr_has_zero_low32(&arguments[1], zero_low32, depth + 1)
                    && Self::expr_has_zero_low32(&arguments[2], zero_low32, depth + 1)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "int_convert" | "uint_convert" | "sign_extend" | "zero_extend"
                ) && !matches!(expression.ty, TypeConstraint::Integer { width, .. } if width < 64) =>
            {
                Self::expr_has_zero_low32(operand, zero_low32, depth + 1)
            }
            _ => false,
        }
    }

    fn is_select_name(name: &Arc<str>) -> bool {
        matches!(name.as_ref(), "ssa.select" | "cselect")
    }

    fn reads_local(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id))
    }

    fn collect_assignments_by_local(method: &SemanticMethod) -> AssignmentsByLocal {
        let mut assigns_by_local: AssignmentsByLocal = IndexMap::new();
        for block in method.blocks.iter() {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns_by_local.entry(*id).or_default().push((
                        block.id,
                        index as i32,
                        value.clone(),
                    ));
                }
            }
        }

        assigns_by_local
    }

    /// 复制图强连通分量等价折叠：多赋值的已覆盖非 byref 局部，若沿局部复制边可达的
    /// 整个 φ-web 的所有外部非复制定义都是纯算术表达式且结构等价，则该分量里每个局部恒等于该纯表达式。
    fn collect_agreed_pure_definitions(
        &mut self,
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
    ) {
        fn is_expandable(
            facts: &AccessPathFacts,
            assigns_by_local: &AssignmentsByLocal,
            by_ref_locals: &IndexSet<i32>,
            id: i32,
        ) -> bool {
            if !facts.is_covered(id)
                || by_ref_locals.contains(&id)
                || !assigns_by_local.contains_key(&id)
            {
                return false;
            }
            let defs = &assigns_by_local[&id];
            if defs.is_empty() {
                return false;
            }

            if defs.len() == 1 {
                let rhs = &defs[0].2;
                return matches!(rhs.kind, SemanticExpressionKind::Local { .. })
                    || facts.is_pure_arithmetic(rhs, 0);
            }

            true
        }

        for _round in 0..4 {
            let mut added: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
            for (start_id, start_defs) in assigns_by_local.iter() {
                if start_defs.len() < 2
                    || self.agreed_pure.contains_key(start_id)
                    || !self.is_covered(*start_id)
                    || by_ref_locals.contains(start_id)
                {
                    continue;
                }

                let mut visited: HashSet<i32> = HashSet::from([*start_id]);
                let mut queue: VecDeque<i32> = VecDeque::new();
                queue.push_back(*start_id);
                let mut agreed: Option<Arc<SemanticExpression>> = None;
                let mut valid = true;

                while let Some(current) = queue.pop_front() {
                    if !valid {
                        break;
                    }
                    for (_, _, rhs) in assigns_by_local.get(&current).cloned().unwrap_or_default() {
                        if let SemanticExpressionKind::Local { id: next_id, .. } = &rhs.kind
                            && is_expandable(self, assigns_by_local, by_ref_locals, *next_id)
                        {
                            if visited.insert(*next_id) {
                                queue.push_back(*next_id);
                            }
                            continue;
                        }

                        if !self.is_pure_arithmetic(&rhs, 0) {
                            valid = false;
                            break;
                        }

                        match &agreed {
                            None => agreed = Some(rhs.clone()),
                            Some(existing) => {
                                if !self.same_pure_expression(
                                    existing,
                                    &rhs,
                                    assigns_by_local,
                                    by_ref_locals,
                                    0,
                                ) {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                    }
                }

                if valid && let Some(agreed) = agreed {
                    added.insert(*start_id, agreed);
                }
            }

            if added.is_empty() {
                break;
            }

            for (id, expr) in added {
                self.agreed_pure.insert(id, expr);
            }
        }
    }

    fn unwrap_pure_copy(
        &self,
        expression: &Arc<SemanticExpression>,
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
    ) -> Arc<SemanticExpression> {
        let mut current: Arc<SemanticExpression> = expression.clone();
        for _ in 0..16 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let id = *id;
            if let Some(agreed) = self.agreed_pure.get(&id) {
                current = agreed.clone();
                continue;
            }

            if self.is_covered(id)
                && !by_ref_locals.contains(&id)
                && let Some(defs) = assigns_by_local.get(&id)
                && defs.len() == 1
                && (matches!(
                    defs[0].2.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) || self.is_pure_arithmetic(&defs[0].2, 0))
            {
                current = defs[0].2.clone();
                continue;
            }

            break;
        }

        current
    }

    fn same_pure_expression(
        &self,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
        depth: i32,
    ) -> bool {
        if depth > 32 {
            return false;
        }

        let left = self.unwrap_pure_copy(left, assigns_by_local, by_ref_locals);
        let right = self.unwrap_pure_copy(right, assigns_by_local, by_ref_locals);

        if let (Some(lv), Some(rv)) = (Self::try_integer(&left), Self::try_integer(&right)) {
            return lv == rv;
        }

        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Unary {
                    operator: ao,
                    operand: av,
                },
                SemanticExpressionKind::Unary {
                    operator: bo,
                    operand: bv,
                },
            ) => {
                ao == bo
                    && self.same_pure_expression(av, bv, assigns_by_local, by_ref_locals, depth + 1)
            }
            (
                SemanticExpressionKind::Binary {
                    operator: ao,
                    left: al,
                    right: ar,
                },
                SemanticExpressionKind::Binary {
                    operator: bo,
                    left: bl,
                    right: br,
                },
            ) if ao == bo => {
                if self.same_pure_expression(al, bl, assigns_by_local, by_ref_locals, depth + 1)
                    && self.same_pure_expression(ar, br, assigns_by_local, by_ref_locals, depth + 1)
                {
                    return true;
                }

                matches!(ao.as_ref(), "+" | "*" | "&" | "|" | "^")
                    && self.same_pure_expression(al, br, assigns_by_local, by_ref_locals, depth + 1)
                    && self.same_pure_expression(ar, bl, assigns_by_local, by_ref_locals, depth + 1)
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: an,
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: bn,
                    arguments: ba,
                    ..
                },
            ) if an == bn && aa.len() == ba.len() => {
                if matches!(an.as_ref(), "ptr.add" | "arm64.add")
                    && aa.len() == 2
                    && self.same_pure_expression(
                        &Arc::new(aa[0].clone()),
                        &Arc::new(ba[1].clone()),
                        assigns_by_local,
                        by_ref_locals,
                        depth + 1,
                    )
                    && self.same_pure_expression(
                        &Arc::new(aa[1].clone()),
                        &Arc::new(ba[0].clone()),
                        assigns_by_local,
                        by_ref_locals,
                        depth + 1,
                    )
                {
                    return true;
                }

                aa.iter().zip(ba.iter()).all(|(a, b)| {
                    self.same_pure_expression(
                        &Arc::new(a.clone()),
                        &Arc::new(b.clone()),
                        assigns_by_local,
                        by_ref_locals,
                        depth + 1,
                    )
                })
            }
            (
                SemanticExpressionKind::Call {
                    display_name: ad,
                    receiver: Some(ar),
                    arguments: aa,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: bd,
                    receiver: Some(br),
                    arguments: ba,
                    ..
                },
            ) if ad == bd && aa.len() == ba.len() => {
                self.same_pure_expression(ar, br, assigns_by_local, by_ref_locals, depth + 1)
                    && aa.iter().zip(ba.iter()).all(|(a, b)| {
                        self.same_pure_expression(
                            &Arc::new(a.clone()),
                            &Arc::new(b.clone()),
                            assigns_by_local,
                            by_ref_locals,
                            depth + 1,
                        )
                    })
            }
            _ => Arc::ptr_eq(&left, &right),
        }
    }

    /// 识别 C# `fixed (T* p = arr)` 编译出的可空数据指针局部。
    fn collect_pinned_array_bases(
        &mut self,
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
    ) {
        for (local_id, defs) in assigns_by_local.iter() {
            if defs.is_empty() || !self.is_covered(*local_id) || by_ref_locals.contains(local_id) {
                continue;
            }

            let mut common_base: Option<Arc<SemanticExpression>> = None;
            let mut all_valid = true;
            let mut has_non_null = false;
            let mut has_null_or_select = false;
            for (_, _, value) in defs {
                if Self::try_integer(value) == Some(0) {
                    has_null_or_select = true;
                    continue;
                }

                if let Some((array_base, is_select)) = Self::try_pinned_array_offset(value)
                    && matches!(
                        array_base.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                {
                    has_non_null = true;
                    has_null_or_select |= is_select;
                    match &common_base {
                        None => common_base = Some(array_base),
                        Some(existing) => {
                            if !Self::same_value(existing, &array_base) {
                                all_valid = false;
                                break;
                            }
                        }
                    }
                    continue;
                }

                all_valid = false;
                break;
            }

            let Some(common_base) = common_base else {
                continue;
            };
            if !all_valid || !has_non_null {
                continue;
            }

            // 单赋值且无 null / select 的情形已由 TryPureDefinition / TryInteriorPointer 处理。
            if defs.len() == 1 && !has_null_or_select {
                continue;
            }

            if !self.is_stable(&common_base) {
                // 快照局部：必须不被按引用取走，且每次写快照之后紧接着就是写本指针局部。
                let SemanticExpressionKind::Local { id: snap_id, .. } = &common_base.kind else {
                    continue;
                };
                if by_ref_locals.contains(snap_id) {
                    continue;
                }
                let Some(snap_defs) = assigns_by_local.get(snap_id) else {
                    continue;
                };
                let pointer_sites: HashSet<(i32, i32)> = defs
                    .iter()
                    .map(|(block, index, _)| (*block, *index))
                    .collect();
                if !snap_defs
                    .iter()
                    .all(|(block, index, _)| pointer_sites.contains(&(*block, index + 1)))
                {
                    continue;
                }
            }

            self.pinned_array_bases.insert(
                *local_id,
                (common_base, ManagedArrayType::VECTOR_OFFSET as i64),
            );
        }
    }

    /// 收集所有只接收「数组内部数据指针」的局部。
    fn collect_interior_array_data_locals(
        &mut self,
        assigns_by_local: &AssignmentsByLocal,
        by_ref_locals: &IndexSet<i32>,
    ) {
        loop {
            let mut changed = false;
            for (local_id, defs) in assigns_by_local.iter() {
                if defs.is_empty()
                    || self.interior_array_data_locals.contains(local_id)
                    || !self.is_covered(*local_id)
                    || by_ref_locals.contains(local_id)
                {
                    continue;
                }

                let mut has_interior = false;
                let mut all_compatible = true;
                for (_, _, value) in defs {
                    match self.is_interior_or_zero(value) {
                        Some(is_interior) => has_interior |= is_interior,
                        None => {
                            all_compatible = false;
                            break;
                        }
                    }
                }

                if all_compatible && has_interior {
                    self.interior_array_data_locals.insert(*local_id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn is_interior_or_zero(&self, expr: &Arc<SemanticExpression>) -> Option<bool> {
        if matches!(
            &expr.kind,
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Null,
                ..
            }
        ) || Self::try_integer(expr) == Some(0)
        {
            return Some(false);
        }

        if Self::try_pinned_array_offset(expr).is_some() {
            return Some(true);
        }

        if let SemanticExpressionKind::Local { id, .. } = &expr.kind
            && self.interior_array_data_locals.contains(id)
        {
            return Some(true);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expr.kind
            && Self::is_select_name(name)
            && arguments.len() == 3
        {
            let true_int = self.is_interior_or_zero(&Arc::new(arguments[1].clone()))?;
            let false_int = self.is_interior_or_zero(&Arc::new(arguments[2].clone()))?;
            return Some(true_int || false_int);
        }

        None
    }

    pub fn try_pinned_array_offset(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && Self::is_select_name(name)
            && arguments.len() == 3
        {
            if Self::try_integer(&arguments[1]) == Some(0)
                && let Some(base) = Self::try_array_data_pointer(&Arc::new(arguments[2].clone()))
            {
                return Some((base, true));
            }
            if Self::try_integer(&arguments[2]) == Some(0)
                && let Some(base) = Self::try_array_data_pointer(&Arc::new(arguments[1].clone()))
            {
                return Some((base, true));
            }
            return None;
        }

        Self::try_array_data_pointer(expression).map(|base| (base, false))
    }

    pub fn try_array_data_pointer(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (left, right) = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => (left.clone(), right.clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            ),
            _ => return None,
        };

        if Self::try_integer(&right) == Some(ManagedArrayType::VECTOR_OFFSET as i64)
            && ManagedArrayType::is_single_dimensional(&left.ty)
        {
            return Some(left);
        }

        if Self::try_integer(&left) == Some(ManagedArrayType::VECTOR_OFFSET as i64)
            && ManagedArrayType::is_single_dimensional(&right.ty)
        {
            return Some(right);
        }

        None
    }

    pub fn try_pinned_array_base(&self, local_id: i32) -> Option<(Arc<SemanticExpression>, i64)> {
        self.pinned_array_bases.get(&local_id).cloned()
    }

    pub fn assign_count(&self, local: i32) -> i32 {
        self.assign_counts.get(&local).copied().unwrap_or(0)
    }

    /// 值在整个方法里只有一个：没被赋值（入参 / 外部）或只写一次。
    pub fn is_stable(&self, expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.assign_count(*id) <= 1 && self.is_covered(*id)
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                !self.assigned_parameters.contains(index)
            }
            _ => false,
        }
    }

    /// 写一次的局部的定义（不要求纯）；片段折叠时回退到外层到达定义。
    pub fn single_definition(&self, local: i32) -> Option<Arc<SemanticExpression>> {
        if self.assign_count(local) == 1
            && self.is_covered(local)
            && let Some(value) = self.single.get(&local)
        {
            return Some(value.clone());
        }
        if self.assign_count(local) == 0
            && let Some(outer) = self
                .outer_definitions
                .as_ref()
                .and_then(|outer| outer.get(&local))
        {
            return Some(outer.clone());
        }
        None
    }

    pub fn try_pure_definition(&self, local: i32) -> Option<Arc<SemanticExpression>> {
        if let Some(agreed) = self.agreed_pure.get(&local) {
            return Some(agreed.clone());
        }

        if self.assign_count(local) == 1
            && self.is_covered(local)
            && let Some(value) = self.single.get(&local)
            && self.is_pure_arithmetic(value, 0)
        {
            return Some(value.clone());
        }

        if self.assign_count(local) == 0
            && let Some(outer) = self
                .outer_definitions
                .as_ref()
                .and_then(|outer| outer.get(&local))
            && self.is_pure_arithmetic(outer, 0)
        {
            return Some(outer.clone());
        }

        None
    }

    fn collect_array_rank_witnesses(&self) -> IndexMap<i32, i32> {
        let mut ranks: IndexMap<i32, i32> = IndexMap::new();
        for block in self.method.blocks.iter() {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    if let SemanticExpressionKind::Call {
                        display_name,
                        receiver: Some(receiver),
                        arguments,
                        ..
                    } = &expression.kind
                        && matches!(
                            display_name.as_ref(),
                            "GetLength" | "GetUpperBound" | "GetLowerBound"
                        )
                        && !arguments.is_empty()
                        && let Some(dimension) = Self::try_integer(&arguments[0])
                        && (0..32).contains(&dimension)
                    {
                        self.witness_array_rank(
                            &mut ranks,
                            receiver.as_ref(),
                            dimension as i32 + 1,
                        );
                    }

                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && arguments.len() >= 2
                        && let Some(offset) = Self::try_integer(&arguments[1])
                        && offset >= ManagedArrayType::BOUNDS_STRIDE as i64
                        && offset % ManagedArrayType::BOUNDS_STRIDE as i64 == 0
                    {
                        let bounds_candidate = &arguments[0];
                        let defined = match &bounds_candidate.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                self.single_definition(*id)
                            }
                            _ => None,
                        };
                        let deref: &SemanticExpression = match &defined {
                            Some(definition)
                                if matches!(bounds_candidate.kind, SemanticExpressionKind::Local { .. }) =>
                            {
                                definition.as_ref()
                            }
                            _ => bounds_candidate,
                        };
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name: deref_name,
                            arguments: deref_args,
                            ..
                        } = &deref.kind
                            && matches!(deref_name.as_ref(), "load.unknown" | "load.compound")
                            && deref_args.len() >= 2
                            && Self::try_integer(&deref_args[1])
                                == Some(ManagedArrayType::BOUNDS_OFFSET as i64)
                        {
                            let array = &deref_args[0];
                            let array_rank_ok = ManagedArrayType::rank_of(&array.ty) >= 1
                                || (matches!(array.kind, SemanticExpressionKind::Local { id, .. } if self.single_definition(id).is_some_and(|definition| ManagedArrayType::rank_of(&definition.ty) >= 1)));
                            if array_rank_ok {
                                self.witness_array_rank(
                                    &mut ranks,
                                    array,
                                    (offset / ManagedArrayType::BOUNDS_STRIDE as i64) as i32 + 1,
                                );
                            }
                        }
                    }
                });
            }
        }

        ranks
    }

    fn witness_array_rank(
        &self,
        ranks: &mut IndexMap<i32, i32>,
        array: &SemanticExpression,
        rank: i32,
    ) {
        if rank < 2 {
            return;
        }

        if let SemanticExpressionKind::Local { id, .. } = &array.kind {
            let entry = ranks.entry(*id).or_insert(0);
            *entry = (*entry).max(rank);
            if let Some(SemanticExpressionKind::Local { id: inner, .. }) = self
                .single_definition(*id)
                .as_ref()
                .map(|definition| &definition.kind)
            {
                let inner = *inner;
                let entry = ranks.entry(inner).or_insert(0);
                *entry = (*entry).max(rank);
            }
        }
    }

    /// 写一次、只由常量 / 局部 / 整数运算组成，但用到了写多次的局部的定义：
    /// 只要从定义到这次使用之间这些局部没被改过，在使用点展开还是同一个值。
    pub fn try_register_stable_definition(
        &self,
        local: i32,
        use_site: (i32, i32),
    ) -> Option<Arc<SemanticExpression>> {
        if self.assign_count(local) != 1 || !self.is_covered(local) {
            return None;
        }
        let value = self.single.get(&local)?.clone();

        // C# `_stability ??= new SemanticValueStability(_method)` 懒缓存：
        // `SemanticValueStability` 自有克隆的方法（`new(&SemanticMethod)` 内克隆），
        // 故可存进本结构体的 `RefCell<Option<…>>`。
        if Self::is_arithmetic_over_registers(&value, 0) {
            let mut slot = self.stability.borrow_mut();
            if slot.is_none() {
                *slot = Some(SemanticValueStability::new(&self.method));
            }
            let stability = slot.as_ref().expect("just filled");
            let single: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::from([(local, value)]);
            return stability
                .register_stable_definitions_at(&single, use_site.0, use_site.1)
                .try_get(local);
        }

        // 定义里含字段读：用完整内存稳定性分析核对从定义到使用点之间没有改写任何依赖。
        if Self::is_arithmetic_with_fields(&value, 0) {
            let mut slot = self.stability.borrow_mut();
            if slot.is_none() {
                *slot = Some(SemanticValueStability::new(&self.method));
            }
            let stability = slot.as_ref().expect("just filled");
            if stability.is_stable_at(local, &value, use_site.0, use_site.1) {
                return Some(value);
            }
        }

        None
    }

    fn is_immutable_array_query(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call { display_name, receiver: Some(receiver), arguments, .. }
            if display_name.as_ref() == "GetLength"
                && arguments.len() == 1
                && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
                && ManagedArrayType::is_array(&receiver.ty))
    }

    fn is_arithmetic_over_registers(expression: &Arc<SemanticExpression>, depth: i32) -> bool {
        depth <= 32
            && match &expression.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-" | "<<" | ">>" | "*") => {
                    Self::is_arithmetic_over_registers(left, depth + 1)
                        && Self::is_arithmetic_over_registers(right, depth + 1)
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "&"
                    && (Self::try_integer(left) == Some(0xFFFF_FFFF)
                        || Self::try_integer(right) == Some(0xFFFF_FFFF)) =>
                {
                    Self::is_arithmetic_over_registers(left, depth + 1)
                        && Self::is_arithmetic_over_registers(right, depth + 1)
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                    ) =>
                {
                    Self::is_arithmetic_over_registers(operand, depth + 1)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ) && arguments.len() == 2 =>
                {
                    arguments.iter().all(|argument| {
                        Self::is_arithmetic_over_registers(&Arc::new(argument.clone()), depth + 1)
                    })
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if Self::is_immutable_array_query(expression) => {
                    Self::is_arithmetic_over_registers(receiver, depth + 1)
                }
                _ => false,
            }
    }

    fn is_arithmetic_with_fields(expression: &Arc<SemanticExpression>, depth: i32) -> bool {
        depth <= 32
            && match &expression.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Field { receiver, .. } => {
                    receiver.is_none()
                        || receiver.as_ref().is_some_and(|receiver| {
                            Self::is_arithmetic_with_fields(receiver, depth + 1)
                        })
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-" | "<<" | ">>" | "*") => {
                    Self::is_arithmetic_with_fields(left, depth + 1)
                        && Self::is_arithmetic_with_fields(right, depth + 1)
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "&"
                    && (Self::try_integer(left) == Some(0xFFFF_FFFF)
                        || Self::try_integer(right) == Some(0xFFFF_FFFF)) =>
                {
                    Self::is_arithmetic_with_fields(left, depth + 1)
                        && Self::is_arithmetic_with_fields(right, depth + 1)
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                    ) =>
                {
                    Self::is_arithmetic_with_fields(operand, depth + 1)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ) && arguments.len() == 2 =>
                {
                    arguments.iter().all(|argument| {
                        Self::is_arithmetic_with_fields(&Arc::new(argument.clone()), depth + 1)
                    })
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if Self::is_immutable_array_query(expression) => {
                    Self::is_arithmetic_with_fields(receiver, depth + 1)
                }
                _ => false,
            }
    }

    pub fn is_pure_arithmetic(&self, expression: &Arc<SemanticExpression>, depth: i32) -> bool {
        depth <= 32
            && match &expression.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Local { id, .. } => {
                    self.is_stable(expression) || self.agreed_pure.contains_key(id)
                }
                SemanticExpressionKind::Parameter { .. } => self.is_stable(expression),
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-" | "<<" | ">>" | "*") => {
                    self.is_pure_arithmetic(left, depth + 1)
                        && self.is_pure_arithmetic(right, depth + 1)
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "&"
                    && (Self::try_integer(left) == Some(0xFFFF_FFFF)
                        || Self::try_integer(right) == Some(0xFFFF_FFFF)) =>
                {
                    self.is_pure_arithmetic(left, depth + 1)
                        && self.is_pure_arithmetic(right, depth + 1)
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                    ) =>
                {
                    self.is_pure_arithmetic(operand, depth + 1)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add"
                        | "arm64.add"
                        | "ptr.subtract"
                        | "arm64.sub"
                        | ADDRESS_WRITEBACK
                        | STORE_WRITEBACK
                ) && arguments.len() == 2 =>
                {
                    arguments.iter().all(|argument| {
                        self.is_pure_arithmetic(&Arc::new(argument.clone()), depth + 1)
                    })
                }
                // 扩展后移位（int 下标乘元素宽）：纯位运算。
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "arm64.sbfiz" | "arm64.ubfiz")
                    && arguments.len() == 3 =>
                {
                    arguments.iter().all(|argument| {
                        self.is_pure_arithmetic(&Arc::new(argument.clone()), depth + 1)
                    })
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if Self::is_immutable_array_query(expression) => {
                    self.is_pure_arithmetic(receiver, depth + 1)
                }
                _ => false,
            }
    }

    /// 基址必须是硬约束定型的托管对象：形参、metadata 定型的字段 / 元素 / 调用结果、
    /// 或这些值的写一次局部。intrinsic 结果上的 `ref T` 不算。
    pub fn is_trusted_base(&self, expression: &SemanticExpression) -> (bool, String) {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                if Self::is_trusted_intrinsic_object(expression) {
                    (true, String::new())
                } else {
                    (false, "base:intrinsic".to_string())
                }
            }
            SemanticExpressionKind::Local { id, .. } if self.intrinsic_defined.contains(id) => {
                (false, "base:intrinsic-local".to_string())
            }
            SemanticExpressionKind::Local { id, .. }
                if self.interior_array_data_locals.contains(id) =>
            {
                (false, "base:interior-array-pointer".to_string())
            }
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                if !self.is_stable(expression) =>
            {
                // 写多次的基址局部在汇合处仍唯一，读字段本身没问题；只是不能把它的某个定义展开。
                (true, String::new())
            }
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Dereference { .. } => (true, String::new()),
            // 类型测试成功边上收窄成的显式转换：被转的值可信，转换后的类型由测试证明。
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if operator.as_ref() == "cast"
                && matches!(expression.ty, TypeConstraint::ManagedReference { .. }) =>
            {
                self.is_trusted_base(operand)
            }
            _ => (false, format!("base:{}", expression_kind_name(expression))),
        }
    }

    fn is_trusted_intrinsic_object(intrinsic: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return false;
        };
        name.as_ref() == CAUGHT_EXCEPTION_NAME
            || (name.as_ref() == "object_new"
                && matches!(
                    intrinsic.ty,
                    TypeConstraint::ManagedReference { ty: Some(_), .. }
                ))
    }

    pub fn is_base_type(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { ty: Some(_), .. }
                | TypeConstraint::ManagedByRef { ty: Some(_), .. }
        )
    }

    pub fn same_value(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => Arc::ptr_eq(left, right),
        }
    }

    /// 类型键按内容比较。
    pub fn same_type(left: Option<&TypeKey>, right: Option<&TypeKey>) -> bool {
        same_type(left, right)
    }

    pub fn try_integer(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        // C# 按 boxed 整数类型逐一收（long/ulong/int/uint/short/ushort/byte/sbyte），
        // char 与浮点不算整数常量。
        match value {
            khymics_core::ir::ConstValue::I64(v) => Some(*v),
            khymics_core::ir::ConstValue::U64(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::I32(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::U32(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::I16(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::U16(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::U8(v) => Some(*v as i64),
            khymics_core::ir::ConstValue::I8(v) => Some(*v as i64),
            _ => None,
        }
    }
}

/// 类型键按内容比较（保留的既有 API；`TypeKey` 的默认相等对泛型实参按引用比，
// 分别构造的 `List<int>` 会判成不等）。
pub fn same_type(left: Option<&TypeKey>, right: Option<&TypeKey>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.assembly == b.assembly
                && a.namespace == b.namespace
                && a.name == b.name
                && a.generic_arguments.len() == b.generic_arguments.len()
                && a.generic_arguments
                    .iter()
                    .zip(b.generic_arguments.iter())
                    .all(|(x, y)| same_type(Some(x), Some(y)))
        }
        _ => false,
    }
}

fn expression_kind_name(expression: &SemanticExpression) -> &'static str {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}
