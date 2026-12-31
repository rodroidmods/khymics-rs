//! Port of `Khymics.Decompiler/Semantics/JointSolver/JointAnalysisState.cs`.
//!
//! 线性地址求解：（单赋值定义链上的）frame/alloca/静态地址归一化。
//! NOTE(port): C# `BytePartitionedMemorySsa?`（Analysis 层）已在 Rust 侧落地为
//! `crate::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa`，
//! 本文件以 `Option<Arc<…>>` 持有（C# 引用语义）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticIntrinsicKind, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa;

use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

/// 线性地址的根种类。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinearAddressKind {
    #[default]
    Unknown = 0,
    StaticFrame = 1,
    DynamicAlloca = 2,
    HeapObject = 3,
    StaticFields = 4,
}

/// 线性地址：（根种类， 根号/站点号， 位移， 元素类型）。
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LinearAddress {
    pub kind: LinearAddressKind,
    pub root_id: i32,
    pub offset: i64,
    pub element_type: Option<TypeKey>,
}

impl LinearAddress {
    pub fn new(
        kind: LinearAddressKind,
        root_id: i32,
        offset: i64,
        element_type: Option<TypeKey>,
    ) -> Self {
        Self {
            kind,
            root_id,
            offset,
            element_type,
        }
    }

    pub fn is_frame(&self) -> bool {
        self.kind == LinearAddressKind::StaticFrame
    }

    pub fn is_alloca(&self) -> bool {
        self.kind == LinearAddressKind::DynamicAlloca
    }
}

/// 动态 alloca 站点（`alloca_i = base - align16(sizeof(T))`）。
#[derive(Clone, Debug)]
pub struct SemanticAllocaSite {
    pub site_id: i32,
    pub local_id: i32,
    pub element_type: TypeKey,
    pub size_expression: Arc<SemanticExpression>,
    pub parent_alloca_site_id: Option<i32>,
}

impl SemanticAllocaSite {
    pub fn new(
        site_id: i32,
        local_id: i32,
        element_type: TypeKey,
        size_expression: Arc<SemanticExpression>,
        parent_alloca_site_id: Option<i32>,
    ) -> Self {
        Self {
            site_id,
            local_id,
            element_type,
            size_expression,
            parent_alloca_site_id,
        }
    }
}

fn try_int64(expression: &SemanticExpression) -> Option<i64> {
    super::semantic_constants::SemanticConstants::try_int64(expression)
}

/// 线性地址分析状态：在 `UnifiedJointSolver.Solve` 一轮里共享，
/// 持有 alloca 站点表与单赋值定义视图。`MemorySsa` 是 SSA 层的字节分区记忆，
/// 这里只透传，不参与线性地址求解。
pub struct JointAnalysisState {
    method: SemanticMethod,
    fields: Option<Arc<dyn IInstanceFieldLookup>>,
    abi: Option<Arc<dyn AbiLayoutClassifier>>,
    memory_ssa: Option<Arc<BytePartitionedMemorySsa>>,
    local_addresses: IndexMap<i32, LinearAddress>,
    allocas_by_local: IndexMap<i32, SemanticAllocaSite>,
    allocas_by_site: IndexMap<i32, SemanticAllocaSite>,
    single_definitions: IndexMap<i32, Arc<SemanticExpression>>,
    definition_counts: IndexMap<i32, i32>,
}

impl JointAnalysisState {
    fn new(
        method: SemanticMethod,
        fields: Option<Arc<dyn IInstanceFieldLookup>>,
        abi: Option<Arc<dyn AbiLayoutClassifier>>,
        memory_ssa: Option<Arc<BytePartitionedMemorySsa>>,
        single_definitions: IndexMap<i32, Arc<SemanticExpression>>,
        definition_counts: IndexMap<i32, i32>,
    ) -> Self {
        Self {
            method,
            fields,
            abi,
            memory_ssa,
            local_addresses: IndexMap::new(),
            allocas_by_local: IndexMap::new(),
            allocas_by_site: IndexMap::new(),
            single_definitions,
            definition_counts,
        }
    }

    pub fn method(&self) -> &SemanticMethod {
        &self.method
    }

    pub fn fields(&self) -> Option<&dyn IInstanceFieldLookup> {
        self.fields.as_deref()
    }

    pub fn abi(&self) -> Option<&dyn AbiLayoutClassifier> {
        self.abi.as_deref()
    }

    pub fn memory_ssa(&self) -> Option<&BytePartitionedMemorySsa> {
        self.memory_ssa.as_deref()
    }

    /// 供 sibling 文件按 C# `JointAnalysisState.Build(current, state.Fields, state.Abi, state.MemorySsa)` 重建状态。
    pub(crate) fn fields_arc(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        self.fields.clone()
    }

    pub(crate) fn abi_arc(&self) -> Option<Arc<dyn AbiLayoutClassifier>> {
        self.abi.clone()
    }

    pub(crate) fn memory_ssa_arc(&self) -> Option<Arc<BytePartitionedMemorySsa>> {
        self.memory_ssa.clone()
    }

    pub fn local_addresses(&self) -> &IndexMap<i32, LinearAddress> {
        &self.local_addresses
    }

    pub fn allocas_by_site(&self) -> &IndexMap<i32, SemanticAllocaSite> {
        &self.allocas_by_site
    }

    pub fn allocas_by_local(&self) -> &IndexMap<i32, SemanticAllocaSite> {
        &self.allocas_by_local
    }

    pub fn single_definitions(&self) -> &IndexMap<i32, Arc<SemanticExpression>> {
        &self.single_definitions
    }

    pub fn definition_count(&self, local_id: i32) -> i32 {
        self.definition_counts.get(&local_id).copied().unwrap_or(0)
    }

    pub fn build(
        method: SemanticMethod,
        fields: Option<Arc<dyn IInstanceFieldLookup>>,
        abi: Option<Arc<dyn AbiLayoutClassifier>>,
        memory_ssa: Option<Arc<BytePartitionedMemorySsa>>,
    ) -> JointAnalysisState {
        let mut single_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut def_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut multi: HashSet<i32> = HashSet::new();

        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    let count = def_counts.get(id).copied().unwrap_or(0) + 1;
                    def_counts.insert(*id, count);
                    if count == 1 {
                        single_defs.insert(*id, value.clone());
                    } else {
                        single_defs.shift_remove(id);
                        multi.insert(*id);
                    }
                }
            }
        }
        let _ = multi;

        let mut state =
            JointAnalysisState::new(method, fields, abi, memory_ssa, single_defs, def_counts);
        state.solve_linear_addresses();
        state
    }

    /// 把表达式解析成线性地址（回退到已求解的局部地址）。
    pub fn try_resolve_address(
        &self,
        expression: Option<&Arc<SemanticExpression>>,
    ) -> Option<LinearAddress> {
        let expression = expression?;
        let expression = Self::peel_address_casts(expression);

        match &expression.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                if let Some(address) = self.local_addresses.get(id) {
                    return Some(address.clone());
                }
                let name_is_sp = preferred_name
                    .as_ref()
                    .is_some_and(|name| Self::is_stack_pointer_name(Some(name)));
                if name_is_sp {
                    return Some(LinearAddress::new(
                        LinearAddressKind::StaticFrame,
                        0,
                        0,
                        None,
                    ));
                }
                None
            }
            SemanticExpressionKind::Unknown { reason, .. }
                if Self::is_stack_pointer_unknown_reason(reason) =>
            {
                Some(LinearAddress::new(
                    LinearAddressKind::StaticFrame,
                    0,
                    0,
                    None,
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "sp#0" => {
                Some(LinearAddress::new(
                    LinearAddressKind::StaticFrame,
                    0,
                    0,
                    None,
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let op = operator.as_ref();
                if op == "+" || op == "-" {
                    if let (Some(lhs_addr), Some(delta)) =
                        (self.try_resolve_address(Some(left)), try_int64(right))
                    {
                        let offset = if op == "+" {
                            lhs_addr.offset.wrapping_add(delta)
                        } else {
                            lhs_addr.offset.wrapping_sub(delta)
                        };
                        return Some(LinearAddress { offset, ..lhs_addr });
                    }
                    if op == "+"
                        && let (Some(rhs_addr), Some(delta)) =
                            (self.try_resolve_address(Some(right)), try_int64(left))
                    {
                        return Some(LinearAddress {
                            offset: rhs_addr.offset.wrapping_add(delta),
                            ..rhs_addr
                        });
                    }
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if matches!(
                    expression.intrinsic_kind(),
                    Some(SemanticIntrinsicKind::PtrAdd | SemanticIntrinsicKind::PtrSubtract)
                ) && arguments.len() == 2 =>
            {
                let lhs = Arc::new(arguments[0].clone());
                let rhs = Arc::new(arguments[1].clone());
                if let (Some(base), Some(delta)) =
                    (self.try_resolve_address(Some(&lhs)), try_int64(&rhs))
                {
                    let offset =
                        if expression.intrinsic_kind() == Some(SemanticIntrinsicKind::PtrAdd) {
                            base.offset.wrapping_add(delta)
                        } else {
                            base.offset.wrapping_sub(delta)
                        };
                    return Some(LinearAddress { offset, ..base });
                }
                None
            }
            _ => None,
        }
    }

    /// 从 `(sizeof(T) + 15) & ~15`（或 `& 0x1FFFFFFF0`）里抠出元素类型与原始 `sizeof(T)` 节点。
    pub fn try_extract_aligned_size_of(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<(TypeKey, Arc<SemanticExpression>)> {
        let mut visited = HashSet::new();
        self.try_extract_aligned_size_of_core(expression, &mut visited)
    }

    /// 从表达式里抠出 `sizeof(T)`（含经由单赋值链的情形）。
    pub fn try_extract_raw_size_of(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<(TypeKey, Arc<SemanticExpression>)> {
        let mut visited = HashSet::new();
        self.try_extract_raw_size_of_core(expression, &mut visited)
    }

    fn solve_linear_addresses(&mut self) {
        let mut next_alloca_id = 1i32;

        // 多轮不动点：StaticFrame 根先传播，DynamicAlloca 跟着链（__f__AnonymousType0.ToString 有 9 个）。
        for _round in 0..16 {
            let mut changed = false;
            let entries: Vec<(i32, Arc<SemanticExpression>)> = self
                .single_definitions
                .iter()
                .map(|(id, rhs)| (*id, rhs.clone()))
                .collect();
            for (local_id, rhs) in entries {
                if self.local_addresses.contains_key(&local_id) {
                    continue;
                }
                let peeled = Self::peel_address_casts(&rhs);

                // 1. 直链基址：base ± 常数。
                if let Some(resolved) = self.try_resolve_address(Some(&peeled)) {
                    self.local_addresses.insert(local_id, resolved);
                    changed = true;
                    continue;
                }

                // 2. alloca 链：base - aligned(sizeof(T))。
                let subtraction = match &peeled.kind {
                    SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } if operator.as_ref() == "-" => Some((left.clone(), right.clone())),
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if matches!(
                            peeled.intrinsic_kind(),
                            Some(SemanticIntrinsicKind::PtrSubtract)
                        ) && arguments.len() == 2 =>
                    {
                        Some((
                            Arc::new(arguments[0].clone()),
                            Arc::new(arguments[1].clone()),
                        ))
                    }
                    _ => None,
                };
                if let Some((base_expr, size_expr)) = subtraction
                    && let Some((elem_type, raw_size)) =
                        self.try_extract_aligned_size_of(&size_expr)
                    && let Some(parent_site_id) = self.is_alloca_chain_anchor(&base_expr)
                {
                    let site_id = next_alloca_id;
                    next_alloca_id += 1;
                    let site = SemanticAllocaSite::new(
                        site_id,
                        local_id,
                        elem_type.clone(),
                        raw_size,
                        parent_site_id,
                    );
                    self.allocas_by_local.insert(local_id, site.clone());
                    self.allocas_by_site.insert(site_id, site);
                    self.local_addresses.insert(
                        local_id,
                        LinearAddress::new(
                            LinearAddressKind::DynamicAlloca,
                            site_id,
                            0,
                            Some(elem_type),
                        ),
                    );
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// 返回父站点号（`None` 表示锚在帧上但不是 alloca 链，或根本不是锚）；
    /// 调用方用 `is_some` 判定是否为锚、再取父号。注意帧锚与链尾锚都返回 `Some(none)` 语义：
    /// 本实现把「是锚」与「父号」拆成两步——见下方 `alloca_anchor_parent`。
    fn is_alloca_chain_anchor(&self, base_expr: &Arc<SemanticExpression>) -> Option<Option<i32>> {
        let base_expr = Self::peel_address_casts(base_expr);

        if let Some(resolved) = self.try_resolve_address(Some(&base_expr)) {
            if resolved.kind == LinearAddressKind::StaticFrame {
                return Some(None);
            }
            if resolved.kind == LinearAddressKind::DynamicAlloca && resolved.offset == 0 {
                return Some(Some(resolved.root_id));
            }
        }

        // 未定义（多半是 SSA 从 sp 拆出来的、还没落成 Local，可能是 Unknown("入口 sp 拆解 N"))的 alloca 链。
        if let SemanticExpressionKind::Local { id, .. } = &base_expr.kind
            && self.definition_count(*id) == 0
        {
            return Some(None);
        }

        if let SemanticExpressionKind::Unknown { reason, .. } = &base_expr.kind
            && (Self::is_stack_pointer_unknown_reason(reason) || reason.contains("入口 sp"))
        {
            return Some(None);
        }

        None
    }

    fn try_extract_aligned_size_of_core(
        &self,
        expression: &Arc<SemanticExpression>,
        visited: &mut HashSet<i32>,
    ) -> Option<(TypeKey, Arc<SemanticExpression>)> {
        let expression = Self::peel_int_casts(expression);

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && visited.insert(*id)
            && let Some(def) = self.single_definitions.get(id)
        {
            let def = def.clone();
            return self.try_extract_aligned_size_of_core(&def, visited);
        }

        // 对齐式：(size + 15) & mask 或 mask & (size + 15)。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "&"
        {
            let mut sum_side: Option<Arc<SemanticExpression>> = None;
            if let Some(mask) = try_int64(right)
                && Self::is_stack_alignment_mask(mask)
            {
                sum_side = Some(left.clone());
            } else if let Some(mask) = try_int64(left)
                && Self::is_stack_alignment_mask(mask)
            {
                sum_side = Some(right.clone());
            }

            if let Some(sum_side) = sum_side {
                let sum_side = Self::peel_int_casts(&sum_side);
                if let SemanticExpressionKind::Binary {
                    operator: sum_op,
                    left: a,
                    right: b,
                } = &sum_side.kind
                    && sum_op.as_ref() == "+"
                {
                    let mut inner: Option<Arc<SemanticExpression>> = None;
                    if let Some(rb) = try_int64(b)
                        && matches!(rb, 15 | 7 | 31)
                    {
                        inner = Some(a.clone());
                    } else if let Some(la) = try_int64(a)
                        && matches!(la, 15 | 7 | 31)
                    {
                        inner = Some(b.clone());
                    }
                    if let Some(inner) = inner {
                        // C# 用 `[.. visited]` 拷贝集合，避免对齐式失败路径污染 visited。
                        let mut fresh = visited.clone();
                        return self.try_extract_raw_size_of_core(&inner, &mut fresh);
                    }
                }
            }
        }

        None
    }

    fn try_extract_raw_size_of_core(
        &self,
        expression: &Arc<SemanticExpression>,
        visited: &mut HashSet<i32>,
    ) -> Option<(TypeKey, Arc<SemanticExpression>)> {
        let expression = Self::peel_int_casts(expression);

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && visited.insert(*id)
            && let Some(def) = self.single_definitions.get(id)
        {
            let def = def.clone();
            return self.try_extract_raw_size_of_core(&def, visited);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
            && expression.intrinsic_kind() == Some(SemanticIntrinsicKind::SizeOf)
        {
            if arguments.len() == 1 {
                let type_arg = Arc::new(arguments[0].clone());
                if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &type_arg.kind
                    && let Some(element_type) = Self::try_type_key_from_type_token(&type_arg)
                {
                    return Some((element_type, expression.clone()));
                }
            }

            if let TypeConstraint::ManagedValue {
                ty: direct_type, ..
            } = &expression.ty
                && !direct_type.name.is_empty()
            {
                return Some((direct_type.clone(), expression.clone()));
            }
        }

        None
    }

    fn try_type_key_from_type_token(meta: &SemanticExpression) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty: val_type, .. } = &meta.ty
            && !val_type.name.is_empty()
        {
            return Some(val_type.clone());
        }

        if let TypeConstraint::ManagedReference {
            ty: Some(ref_type), ..
        } = &meta.ty
            && !ref_type.name.is_empty()
            && !(ref_type.namespace.as_ref() == "System" && ref_type.name.as_ref() == "Type")
        {
            return Some(ref_type.clone());
        }

        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &meta.kind else {
            return None;
        };
        let raw = if let Some(rest) = name.strip_prefix("metadata.type:") {
            rest.trim()
        } else if let Some(rest) = name.strip_prefix("typeof:") {
            rest.trim()
        } else {
            return None;
        };
        if raw.is_empty() {
            return None;
        }
        Some(match raw.rfind('.') {
            Some(dot) if dot > 0 => TypeKey::new("", &raw[..dot], &raw[dot + 1..]),
            _ => TypeKey::new("", "", raw),
        })
    }

    pub fn is_stack_alignment_mask(mask: i64) -> bool {
        // `unchecked((long)0xFFFF_FFFF_FFFF_FFF0UL) == -16`，已在首档覆盖。
        matches!(
            mask,
            -16 | -8 | -32 | 0x1_FFFF_FFF0 | 0xFFFF_FFF0 | 0x7FFF_FFF0
        )
    }

    pub fn peel_address_casts(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast"
                            | "zero_extend"
                            | "sign_extend"
                            | "int_convert"
                            | "uint_convert"
                            | "bit_cast"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
    }

    pub fn peel_int_casts(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast"
                            | "zero_extend"
                            | "sign_extend"
                            | "truncate"
                            | "int_convert"
                            | "uint_convert"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
    }

    fn is_stack_pointer_name(name: Option<&str>) -> bool {
        match name {
            Some(name) => {
                name.eq_ignore_ascii_case("sp")
                    || name.eq_ignore_ascii_case("sp#0")
                    || name.eq_ignore_ascii_case("x29")
            }
            None => false,
        }
    }

    fn is_stack_pointer_unknown_reason(reason: &str) -> bool {
        reason.to_ascii_lowercase().contains("sp#0")
            || reason.to_ascii_lowercase().contains("live-in sp")
    }

    fn is_stack_pointer_unknown(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. } => {
                Self::is_stack_pointer_unknown_reason(reason)
            }
            _ => false,
        }
    }
}

// 保持与 C# 一致的未用辅助签名可见性（供 sibling impl 使用）。
#[allow(dead_code)]
fn _unused_marker(state: &JointAnalysisState, expr: &SemanticExpression) -> bool {
    state.fields().is_some()
        || state.abi().is_some()
        || JointAnalysisState::is_stack_pointer_unknown(expr)
}
