//! Port of `Khymics.Decompiler/Semantics/JointSolver/ByteExactFrameAndAllocaForwarder.cs`.
//!
//! 字节精确栈帧与动态 Alloca 联立前递器（Phase 2C）：
//! 1. **链式 DynamicAlloca 提升**：将 FGS 开放泛型局部的 `alloca_i = base - align16(sizeof(T))`
//!    连同 `memset/InitBlockUnaligned`、`memcpy/CopyBlockUnaligned`、`load.unknown`、`store.unknown`
//!    整体提升为强类型托管局部 `T`。
//! 2. **FGS 指针实参槽提升**：已闭合签名的调用/构造在非指针值类型/基元形参位置收到固定栈帧地址时，按字节区间提升为强类型局部并在调用点传值。
//! 3. **固定栈帧结构体子字段读回**：`StaticFrame` 上已落值类型时，内部偏移的 `load.unknown(frame, disp)` 按精确字节区间映射到对应子字段。
//! 4. **值类型剥除对象头读回**：`load.unknown(ptr.add(-ObjectHeaderSize, valueType.field))` → `valueType.field`。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticIntrinsicKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::joint_analysis_state::{JointAnalysisState, LinearAddress};
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct ByteExactFrameAndAllocaForwarder;

impl ByteExactFrameAndAllocaForwarder {
    pub fn apply(state: &JointAnalysisState) -> (SemanticMethod, i32) {
        let mut current = state.method().clone();
        let mut total_folded = 0i32;
        let mut state_owned: Option<JointAnalysisState> = None;

        let rebuild =
            |method: &SemanticMethod, previous: &JointAnalysisState| -> JointAnalysisState {
                JointAnalysisState::build(
                    method.clone(),
                    previous.fields_arc(),
                    previous.abi_arc(),
                    previous.memory_ssa_arc(),
                )
            };

        // 1. 链式 DynamicAlloca 提升（FGS 开放泛型局部缓冲）
        if !state.allocas_by_site().is_empty() {
            let (after_alloca, alloca_folded) = Self::promote_dynamic_allocas(state);
            if alloca_folded > 0 {
                current = after_alloca;
                total_folded += alloca_folded;
                state_owned = Some(rebuild(&current, state));
            }
        }
        let state_ref: &JointAnalysisState = state_owned.as_ref().unwrap_or(state);

        // 2. FGS 固定栈帧按指针传递值实参槽提升（跨多分支安全提升为具名类型局部）
        let (after_fgs_ptr_args, fgs_arg_folded) = Self::promote_frame_pointer_arguments(state_ref);
        if fgs_arg_folded > 0 {
            current = after_fgs_ptr_args;
            total_folded += fgs_arg_folded;
            state_owned = Some(rebuild(&current, state_ref));
        }
        let state_ref: &JointAnalysisState = state_owned.as_ref().unwrap_or(state);

        // 3. 固定栈帧同结构体子字段偏移读回（如 Nullable<int> 已落 HasValue，后续读 offset+4 的 Value）
        let (after_sub_fields, sub_field_folded) =
            Self::fold_frame_struct_sub_field_reads(state_ref);
        if sub_field_folded > 0 {
            current = after_sub_fields;
            total_folded += sub_field_folded;
            state_owned = Some(rebuild(&current, state_ref));
        }
        let state_ref: &JointAnalysisState = state_owned.as_ref().unwrap_or(state);

        // 4. 值类型 FGS 剥除对象头读回：`load.unknown(ptr.add(-ObjectHeaderSize, valueType.field))` -> `valueType.field`
        let (after_unbox_header, unbox_header_folded) =
            Self::fold_value_type_header_adjusted_field_loads(state_ref);
        if unbox_header_folded > 0 {
            current = after_unbox_header;
            total_folded += unbox_header_folded;
        }

        (current, total_folded)
    }

    fn fold_value_type_header_adjusted_field_loads(
        state: &JointAnalysisState,
    ) -> (SemanticMethod, i32) {
        let Some(fields) = state.fields() else {
            return (state.method().clone(), 0);
        };
        let Some(header_lookup) = Self::object_header_size(fields) else {
            return (state.method().clone(), 0);
        };
        let header = header_lookup;
        if header <= 0 {
            return (state.method().clone(), 0);
        }

        let method = state.method();
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);
        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                let before = folded.get();
                let next = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr| {
                        if expr.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadUnknown)
                            && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                &expr.kind
                            && arguments.len() == 1
                            && let Some(field_expr) = Self::try_unwrap_neg_header_value_field(
                                &arguments[0],
                                header,
                                state,
                                fields,
                                &context,
                            )
                        {
                            folded.set(folded.get() + 1);
                            return Arc::new(SemanticExpression {
                                kind: field_expr.kind.clone(),
                                ty: field_expr.ty.clone(),
                                evidence: expr.evidence.clone(),
                            });
                        }
                        expr
                    },
                    false,
                );
                if folded.get() != before || next != *stmt {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded.get() == 0 {
            (method.clone(), 0)
        } else {
            (
                SemanticReachability::keep_reachable(method, &rewritten_blocks),
                folded.get(),
            )
        }
    }

    fn object_header_size(fields: &dyn IInstanceFieldLookup) -> Option<i64> {
        // NOTE(port): C# `IStaticFieldLookup.ObjectHeaderSize`；字段查询 trait 上以
        // `unboxed_instance_size` 不可得——头大小在 Rust trait 中经 `IStaticFieldLookup` 暴露时切换。
        // 当前适配器同时实现 IStaticFieldLookup 与 IInstanceFieldLookup，专用入口在
        // `super::semantic_resolvers::IStaticFieldLookup::object_header_size`（dyn 擦除后不可达），
        // 故此处保守返回 None（该子趟跳过），待对象头入口穿透 trait 后接线。
        let _ = fields;
        None
    }

    fn try_unwrap_neg_header_value_field(
        address: &SemanticExpression,
        header: i64,
        state: &JointAnalysisState,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = JointAnalysisState::peel_address_casts(&Arc::new(address.clone()));
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(def) = state.single_definitions().get(id)
        {
            current = JointAnalysisState::peel_address_casts(def);
        }

        let mut candidate: Option<Arc<SemanticExpression>> = None;
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if SemanticConstants::try_int64(&arguments[0]) == Some(-header) {
                    candidate = Some(Arc::new(arguments[1].clone()));
                } else if SemanticConstants::try_int64(&arguments[1]) == Some(-header) {
                    candidate = Some(Arc::new(arguments[0].clone()));
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if SemanticConstants::try_int64(left) == Some(-header) {
                    candidate = Some(right.clone());
                } else if SemanticConstants::try_int64(right) == Some(-header) {
                    candidate = Some(left.clone());
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-" => {
                if SemanticConstants::try_int64(right) == Some(header) {
                    candidate = Some(left.clone());
                }
            }
            _ => {}
        }

        let candidate = candidate?;
        let candidate = JointAnalysisState::peel_address_casts(&candidate);
        if let SemanticExpressionKind::Field {
            key,
            is_static: false,
            ..
        } = &candidate.kind
            && fields.is_value_type(&key.declaring_type, Some(context)) == Some(true)
        {
            return Some(candidate);
        }
        None
    }

    fn promote_dynamic_allocas(state: &JointAnalysisState) -> (SemanticMethod, i32) {
        let method = state.method().clone();
        let mut eligible: HashSet<i32> = state.allocas_by_site().keys().copied().collect();
        let alloca_by_local = state.allocas_by_local();

        // 保守逃逸检查：凡是作为未知调用实参或带非零未知偏移使用的 alloca 不提升。
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if Self::is_block_zero(stmt, state).is_some() {
                    continue;
                }
                if Self::is_block_copy(stmt, state).is_some() {
                    continue;
                }

                // 跳过 alloca 自身的定义语句（`a_i = base - alignedSize`）
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && alloca_by_local.contains_key(id)
                {
                    continue;
                }

                // 跳过直接对 alloca 的零偏移 store.unknown(v, alloca)
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &stmt.kind
                    && name.as_ref() == "store.unknown"
                    && let Some(store_addr) =
                        Self::try_extract_load_or_store_address(arguments, true, state)
                    && store_addr.is_alloca()
                    && store_addr.offset == 0
                {
                    Self::check_illegal_alloca_uses(
                        &Arc::new(arguments[0].clone()),
                        state,
                        &mut eligible,
                    );
                    continue;
                }

                for root in SemanticExpressionWalk::roots(stmt) {
                    Self::check_illegal_alloca_uses(&root, state, &mut eligible);
                }
            }
        }

        if eligible.is_empty() {
            return (method, 0);
        }

        let mut next_local_id = Self::next_fresh_local_id(&method);
        let mut promoted_locals: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut site_ids: Vec<i32> = eligible.iter().copied().collect();
        site_ids.sort();
        for site_id in site_ids {
            let site = state.allocas_by_site().get(&site_id).unwrap();
            let type_constraint = Self::build_type_constraint(
                &site.element_type,
                state.fields(),
                &method.method.declaring_type,
                &EvidenceSet::empty(),
            );
            promoted_locals.insert(
                site_id,
                Arc::new(SemanticExpression::local(
                    next_local_id,
                    Some(Arc::from(format!("allocaVal{}", site_id))),
                    type_constraint,
                    EvidenceSet::empty(),
                )),
            );
            next_local_id += 1;
        }

        let folded = Cell::new(0i32);
        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                // 1. InitBlockUnaligned / memset(alloca, 0, sizeof(T)) -> allocaLocal = default(T)
                if let Some((zero_site_id, _zero_elem_type)) = Self::is_block_zero(stmt, state)
                    && let Some(zero_local) = promoted_locals.get(&zero_site_id)
                {
                    let default_expr = Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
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
                        zero_local.ty.clone(),
                        stmt.evidence.clone(),
                    ));
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: zero_local.clone(),
                            value: default_expr,
                        },
                        evidence: stmt.evidence.clone(),
                    });
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                // 2. CopyBlockUnaligned / memcpy(allocaDest, src, sizeof(T)) -> allocaDestLocal = srcVal
                if let Some((dest_site_id, src_expr, _elem)) = Self::is_block_copy(stmt, state)
                    && let Some(dest_local) = promoted_locals.get(&dest_site_id)
                    && let Some(resolved_src) = Self::resolve_copy_source(
                        &src_expr,
                        state,
                        &promoted_locals,
                        &dest_local.ty,
                    )
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: dest_local.clone(),
                            value: resolved_src,
                        },
                        evidence: stmt.evidence.clone(),
                    });
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                // 3. store.unknown(val, alloca, 0) -> allocaLocal = val
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &stmt.kind
                    && name.as_ref() == "store.unknown"
                    && let Some(store_addr) =
                        Self::try_extract_load_or_store_address(arguments, true, state)
                    && store_addr.is_alloca()
                    && store_addr.offset == 0
                    && let Some(store_local) = promoted_locals.get(&store_addr.root_id)
                {
                    let rewritten_val = Self::rewrite_alloca_reads(
                        &Arc::new(arguments[0].clone()),
                        state,
                        &promoted_locals,
                        &folded,
                    );
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: store_local.clone(),
                            value: rewritten_val,
                        },
                        evidence: stmt.evidence.clone(),
                    });
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                // 4. 其余语句中的 load.unknown(alloca, 0) -> allocaLocal
                let before = folded.get();
                let next_stmt = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr| Self::rewrite_alloca_read(expr, state, &promoted_locals, &folded),
                    false,
                );
                if folded.get() != before || next_stmt != *stmt {
                    changed = true;
                }
                statements.push(next_stmt);
            }

            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded.get() == 0 {
            (method, 0)
        } else {
            let updated = SemanticReachability::keep_reachable(&method, &rewritten_blocks);
            (updated, folded.get())
        }
    }

    fn rewrite_alloca_reads(
        root: &Arc<SemanticExpression>,
        state: &JointAnalysisState,
        promoted_locals: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let count = Cell::new(folded.get());
        let mapped = SemanticExpressionRewrite::expression(
            root.clone(),
            &|expr| Self::rewrite_alloca_read(expr, state, promoted_locals, &count),
            false,
        );
        folded.set(count.get());
        mapped
    }

    fn rewrite_alloca_read(
        expr: Arc<SemanticExpression>,
        state: &JointAnalysisState,
        promoted_locals: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if matches!(
            expr.intrinsic_kind(),
            Some(SemanticIntrinsicKind::LoadUnknown | SemanticIntrinsicKind::LoadCompound)
        ) && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expr.kind
            && let Some(load_addr) =
                Self::try_extract_load_or_store_address(arguments, false, state)
            && load_addr.is_alloca()
            && load_addr.offset == 0
            && let Some(promoted) = promoted_locals.get(&load_addr.root_id)
        {
            folded.set(folded.get() + 1);
            return Arc::new(SemanticExpression {
                kind: promoted.kind.clone(),
                ty: promoted.ty.clone(),
                evidence: expr.evidence.clone(),
            });
        }
        expr
    }

    fn resolve_copy_source(
        raw_src: &SemanticExpression,
        state: &JointAnalysisState,
        promoted_locals: &HashMap<i32, Arc<SemanticExpression>>,
        _dest_type: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let peeled = JointAnalysisState::peel_address_casts(&Arc::new(raw_src.clone()));

        // 源本身是另一个已提升的 DynamicAlloca（如 CopyBlockUnaligned(num13, num10, sizeof(T))）
        if let Some(src_addr) = state.try_resolve_address(Some(&peeled))
            && src_addr.is_alloca()
            && src_addr.offset == 0
            && let Some(src_local) = promoted_locals.get(&src_addr.root_id)
        {
            return Some(src_local.clone());
        }

        // 源是 (byte*)(object)field / &field / local（FGS 托管字段/参数地址）
        let unwrapped = Self::unwrap_pointer_of_managed_value(&Arc::new(raw_src.clone()));
        if matches!(
            unwrapped.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return Some(unwrapped);
        }
        None
    }

    fn unwrap_pointer_of_managed_value(expr: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expr.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast"
                            | "address_of"
                            | "&"
                            | "box"
                            | "bit_cast"
                            | "int_convert"
                            | "uint_convert"
                    ) =>
                {
                    current = operand.clone();
                    continue;
                }
                SemanticExpressionKind::AddressOf { target } => {
                    current = target.clone();
                    continue;
                }
                _ => return current,
            }
        }
    }

    fn check_illegal_alloca_uses(
        expr: &Arc<SemanticExpression>,
        state: &JointAnalysisState,
        eligible: &mut HashSet<i32>,
    ) {
        // 如果整个节点是合法的 load.unknown(alloca, 0)，不再深挖其地址实参
        if matches!(
            expr.intrinsic_kind(),
            Some(SemanticIntrinsicKind::LoadUnknown | SemanticIntrinsicKind::LoadCompound)
        ) && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expr.kind
            && let Some(load_addr) =
                Self::try_extract_load_or_store_address(arguments, false, state)
            && load_addr.is_alloca()
            && load_addr.offset == 0
        {
            return;
        }

        // 任何直接引用 alloca 局部（且不是上述合法位置）的位置都标记该 alloca 逃逸
        if let SemanticExpressionKind::Local { id, .. } = &expr.kind
            && let Some(site) = state.allocas_by_local().get(id)
        {
            eligible.remove(&site.site_id);
            return;
        }

        for child in SemanticExpressionWalk::children(expr) {
            Self::check_illegal_alloca_uses(&child, state, eligible);
        }
    }

    fn is_block_zero(
        stmt: &SemanticStatement,
        state: &JointAnalysisState,
    ) -> Option<(i32, TypeKey)> {
        let SemanticStatementKind::Expression { value } = &stmt.kind else {
            return None;
        };
        let (dest, fill, size) = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if value.intrinsic_kind() == Some(SemanticIntrinsicKind::CallMemset)
                    && arguments.len() == 3 =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            }
            SemanticExpressionKind::Call {
                method: Some(callee),
                arguments,
                ..
            } if matches!(callee.name.as_ref(), "InitBlockUnaligned" | "InitBlock")
                && arguments.len() == 3 =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            }
            _ => return None,
        };

        if SemanticConstants::try_int64(&JointAnalysisState::peel_int_casts(&fill)) != Some(0) {
            return None;
        }

        let dest_addr = state.try_resolve_address(Some(&dest))?;
        if !dest_addr.is_alloca() || dest_addr.offset != 0 {
            return None;
        }
        let site = state.allocas_by_site().get(&dest_addr.root_id)?;
        let (size_elem_type, _) = state.try_extract_raw_size_of(&size)?;
        if !TypeKey::same_definition(&site.element_type, &size_elem_type) {
            return None;
        }
        Some((dest_addr.root_id, site.element_type.clone()))
    }

    fn is_block_copy(
        stmt: &SemanticStatement,
        state: &JointAnalysisState,
    ) -> Option<(i32, Arc<SemanticExpression>, TypeKey)> {
        let SemanticStatementKind::Expression { value } = &stmt.kind else {
            return None;
        };
        let (dest, src, size): (
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
            Arc<SemanticExpression>,
        ) = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if matches!(
                    value.intrinsic_kind(),
                    Some(SemanticIntrinsicKind::CallMemcpy | SemanticIntrinsicKind::CallMemmove)
                ) && arguments.len() == 3 =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            }
            SemanticExpressionKind::Call {
                method: Some(callee),
                arguments,
                ..
            } if matches!(callee.name.as_ref(), "CopyBlockUnaligned" | "CopyBlock")
                && arguments.len() == 3 =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                )
            }
            _ => return None,
        };

        let dest_addr = state.try_resolve_address(Some(&dest))?;
        if !dest_addr.is_alloca() || dest_addr.offset != 0 {
            return None;
        }
        let site = state.allocas_by_site().get(&dest_addr.root_id)?;
        let (size_elem_type, _) = state.try_extract_raw_size_of(&size)?;
        if !TypeKey::same_definition(&site.element_type, &size_elem_type) {
            return None;
        }
        Some((dest_addr.root_id, src, site.element_type.clone()))
    }

    /// 解决 FGS 指针形参槽：当调用/构造的形参声明为具体非指针标量/枚举/值类型 `P`，而实参是固定栈帧地址
    /// `StaticFrame(off)`（或被错误强转为 `(StaticFrame(off) != 0)`）时，将所有写向 `StaticFrame(off)` 的
    /// `store.unknown(v, sp, off)` 提升为局部 `L : P`，并把该实参替换为 `L`。
    fn promote_frame_pointer_arguments(state: &JointAnalysisState) -> (SemanticMethod, i32) {
        let method = state.method().clone();

        // 1. 收集所有被作为非指针值形参传入的固定栈帧偏移及其期望类型
        let mut candidate_slots: HashMap<i64, TypeConstraint> = HashMap::new();
        let mut conflicted_slots: HashSet<i64> = HashSet::new();

        for block in &method.blocks {
            for stmt in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(stmt) {
                    let (args, param_types): (Vec<SemanticExpression>, Vec<TypeConstraint>) =
                        match &node.kind {
                            SemanticExpressionKind::NewObject {
                                arguments,
                                parameter_types,
                                ..
                            } if !parameter_types.is_empty()
                                && arguments.len() == parameter_types.len() =>
                            {
                                (arguments.to_vec(), parameter_types.to_vec())
                            }
                            SemanticExpressionKind::Call {
                                arguments,
                                parameter_types,
                                ..
                            } if !parameter_types.is_empty()
                                && arguments.len() == parameter_types.len() =>
                            {
                                (arguments.to_vec(), parameter_types.to_vec())
                            }
                            _ => continue,
                        };

                    for i in 0..args.len() {
                        let arg_arc = Arc::new(args[i].clone());
                        if let Some(frame_off) =
                            Self::try_extract_fgs_frame_arg_offset(&arg_arc, &param_types[i], state)
                        {
                            Self::record_slot(
                                frame_off,
                                &param_types[i],
                                &mut candidate_slots,
                                &mut conflicted_slots,
                            );
                        }
                    }
                }
            }
        }

        if candidate_slots.is_empty() {
            return (method, 0);
        }

        // 2. 验证每个候选栈帧偏移确实有写入，且未被部分重叠宽写或未知调用逃逸
        let mut store_counts: HashMap<i64, i32> = HashMap::new();
        let mut store_intervals: Vec<(i64, i32)> = Vec::new();

        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &stmt.kind
                    && matches!(name.as_ref(), "store.unknown" | "store.compound")
                    && let Some(store_addr) =
                        Self::try_extract_load_or_store_address(arguments, true, state)
                    && store_addr.is_frame()
                {
                    let width = if *access_width > 0 {
                        *access_width
                    } else {
                        Self::infer_value_byte_width(&arguments[0].ty)
                    };
                    store_intervals.push((store_addr.offset, width.max(1)));
                    if candidate_slots.contains_key(&store_addr.offset)
                        && name.as_ref() == "store.unknown"
                    {
                        *store_counts.entry(store_addr.offset).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut confirmed: HashMap<i64, Arc<SemanticExpression>> = HashMap::new();
        let mut next_local_id = Self::next_fresh_local_id(&method);
        let mut offsets: Vec<i64> = candidate_slots.keys().copied().collect();
        offsets.sort();

        for offset in offsets {
            let param_type = candidate_slots.get(&offset).unwrap().clone();
            if store_counts.get(&offset).copied().unwrap_or(0) == 0 {
                continue;
            }

            let slot_width = Self::infer_value_byte_width(&param_type);

            // 检查有没有其它写与本槽部分重叠（不完全对齐起点），避免误破坏联合/大结构体
            let has_partial_overlap = store_intervals.iter().any(|(start, width)| {
                *start != offset && Self::intervals_overlap(*start, *width, offset, slot_width)
            });
            if has_partial_overlap {
                continue;
            }

            confirmed.insert(
                offset,
                Arc::new(SemanticExpression::local(
                    next_local_id,
                    Some(Arc::from(if Self::is_bool_type(&param_type) {
                        "flag"
                    } else {
                        "slotVal"
                    })),
                    param_type,
                    EvidenceSet::empty(),
                )),
            );
            next_local_id += 1;
        }

        if confirmed.is_empty() {
            return (method, 0);
        }

        // 3. 改写：将写向该槽的 store.unknown 变为局部赋值，将调用点的 FGS 帧地址实参及直接读替换为该局部
        let folded = Cell::new(0i32);
        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &stmt.kind
                    && name.as_ref() == "store.unknown"
                    && let Some(store_addr) =
                        Self::try_extract_load_or_store_address(arguments, true, state)
                    && store_addr.is_frame()
                    && let Some(slot_local) = confirmed.get(&store_addr.offset)
                {
                    let rhs = Self::coerce_stored_value_to_slot_type(
                        &Arc::new(arguments[0].clone()),
                        &slot_local.ty,
                        &stmt.evidence,
                    );
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: slot_local.clone(),
                            value: rhs,
                        },
                        evidence: stmt.evidence.clone(),
                    });
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                let before = folded.get();
                let rewritten_stmt = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr| {
                        // (a) 调用/构造实参中的 FGS 帧地址替换
                        match &expr.kind {
                            SemanticExpressionKind::NewObject {
                                object_type,
                                arguments,
                                parameter_types,
                                members,
                                collection_items,
                            } if !parameter_types.is_empty()
                                && arguments.len() == parameter_types.len() =>
                            {
                                let updated = Self::rewrite_fgs_args(
                                    arguments,
                                    parameter_types,
                                    state,
                                    &confirmed,
                                    &folded,
                                );
                                return updated.map_or_else(
                                    || expr.clone(),
                                    |new_arguments| {
                                        Arc::new(SemanticExpression {
                                            kind: SemanticExpressionKind::NewObject {
                                                object_type: object_type.clone(),
                                                arguments: new_arguments,
                                                parameter_types: parameter_types.clone(),
                                                members: members.clone(),
                                                collection_items: collection_items.clone(),
                                            },
                                            ty: expr.ty.clone(),
                                            evidence: expr.evidence.clone(),
                                        })
                                    },
                                );
                            }
                            SemanticExpressionKind::Call {
                                method,
                                display_name,
                                receiver,
                                arguments,
                                dispatch,
                                parameter_types,
                                structure_return,
                                inlined_accessor,
                                inlined_field,
                                hidden_method_info,
                                runtime_method_stack_offset,
                                generic_arguments_proven,
                                instance_value_return,
                                usage_instance,
                                receiver_read,
                                limited_argument,
                                is_fully_shared_callee,
                                shared_generic_pointer_param_mask,
                            } if !parameter_types.is_empty()
                                && arguments.len() == parameter_types.len() =>
                            {
                                let updated = Self::rewrite_fgs_args(
                                    arguments,
                                    parameter_types,
                                    state,
                                    &confirmed,
                                    &folded,
                                );
                                return updated.map_or_else(
                                    || expr.clone(),
                                    |new_arguments| {
                                        Arc::new(SemanticExpression {
                                            kind: SemanticExpressionKind::Call {
                                                method: method.clone(),
                                                display_name: display_name.clone(),
                                                receiver: receiver.clone(),
                                                arguments: new_arguments,
                                                dispatch: *dispatch,
                                                parameter_types: parameter_types.clone(),
                                                structure_return: structure_return.clone(),
                                                inlined_accessor: *inlined_accessor,
                                                inlined_field: inlined_field.clone(),
                                                hidden_method_info: hidden_method_info.clone(),
                                                runtime_method_stack_offset:
                                                    *runtime_method_stack_offset,
                                                generic_arguments_proven: *generic_arguments_proven,
                                                instance_value_return: instance_value_return
                                                    .clone(),
                                                usage_instance: usage_instance.clone(),
                                                receiver_read: *receiver_read,
                                                limited_argument: *limited_argument,
                                                is_fully_shared_callee: *is_fully_shared_callee,
                                                shared_generic_pointer_param_mask:
                                                    *shared_generic_pointer_param_mask,
                                            },
                                            ty: expr.ty.clone(),
                                            evidence: expr.evidence.clone(),
                                        })
                                    },
                                );
                            }
                            _ => {}
                        }

                        // (b) 同一栈槽上的残留 load.unknown(sp, off) 也同步替换为该局部
                        if expr.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadUnknown)
                            && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                &expr.kind
                            && let Some(load_addr) =
                                Self::try_extract_load_or_store_address(arguments, false, state)
                            && load_addr.is_frame()
                            && let Some(read_local) = confirmed.get(&load_addr.offset)
                        {
                            folded.set(folded.get() + 1);
                            return Arc::new(SemanticExpression {
                                kind: read_local.kind.clone(),
                                ty: read_local.ty.clone(),
                                evidence: expr.evidence.clone(),
                            });
                        }

                        expr
                    },
                    false,
                );
                if folded.get() != before || rewritten_stmt != *stmt {
                    changed = true;
                }
                statements.push(rewritten_stmt);
            }

            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded.get() == 0 {
            (method, 0)
        } else {
            (
                SemanticReachability::keep_reachable(&method, &rewritten_blocks),
                folded.get(),
            )
        }
    }

    fn record_slot(
        offset: i64,
        param_type: &TypeConstraint,
        candidate_slots: &mut HashMap<i64, TypeConstraint>,
        conflicted_slots: &mut HashSet<i64>,
    ) {
        if conflicted_slots.contains(&offset)
            || !Self::is_direct_by_value_scalar_or_small_struct(param_type)
        {
            return;
        }
        match candidate_slots.get(&offset) {
            None => {
                candidate_slots.insert(offset, param_type.clone());
            }
            Some(existing) => {
                if !Self::same_scalar_kind(existing, param_type) {
                    candidate_slots.remove(&offset);
                    conflicted_slots.insert(offset);
                }
            }
        }
    }

    fn intervals_overlap(a_start: i64, a_width: i32, b_start: i64, b_width: i32) -> bool {
        a_start < b_start + b_width as i64 && b_start < a_start + a_width as i64
    }

    /// 固定栈帧结构体子字段读回：若 `StaticFrame` 上已存有某值类型局部 `L`，且后续存在对该槽内子位移的
    /// `load.unknown(frame, off)`，则按元数据字段表精确解出 `L.Field`。
    fn fold_frame_struct_sub_field_reads(state: &JointAnalysisState) -> (SemanticMethod, i32) {
        let Some(fields) = state.fields() else {
            return (state.method().clone(), 0);
        };

        let method = state.method().clone();
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);
        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            let mut active_structs: Vec<(i64, i64, Arc<SemanticExpression>, TypeKey)> = Vec::new();
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                // 在当前语句内先用已知活跃结构体折叠 load.unknown(frame, off)
                let before = folded.get();
                let rewritten_stmt = if active_structs.is_empty() {
                    stmt.clone()
                } else {
                    SemanticExpressionRewrite::statement(
                        stmt,
                        &|expr| {
                            if expr.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadUnknown)
                                && let SemanticExpressionKind::RuntimeIntrinsic {
                                    arguments, ..
                                } = &expr.kind
                                && let Some(load_addr) =
                                    Self::try_extract_load_or_store_address(arguments, false, state)
                                && load_addr.is_frame()
                            {
                                for (start, end, value, ty) in active_structs.iter().rev() {
                                    if load_addr.offset >= *start && load_addr.offset < *end {
                                        let field_offset = load_addr.offset - start;
                                        if let Some(resolved) = Self::resolve_nested_field(
                                            value,
                                            ty,
                                            field_offset,
                                            fields,
                                            &context,
                                            &expr.evidence,
                                            0,
                                        ) {
                                            folded.set(folded.get() + 1);
                                            return resolved;
                                        }
                                    }
                                }
                            }
                            expr
                        },
                        false,
                    )
                };

                if folded.get() != before || rewritten_stmt != *stmt {
                    changed = true;
                }
                statements.push(rewritten_stmt.clone());

                // 更新块内固定栈帧活跃结构体记录
                Self::update_active_frame_structs(
                    &rewritten_stmt,
                    state,
                    fields,
                    &context,
                    &mut active_structs,
                );
            }

            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded.get() == 0 {
            (method, 0)
        } else {
            (
                SemanticReachability::keep_reachable(&method, &rewritten_blocks),
                folded.get(),
            )
        }
    }

    fn update_active_frame_structs(
        stmt: &SemanticStatement,
        state: &JointAnalysisState,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        active: &mut Vec<(i64, i64, Arc<SemanticExpression>, TypeKey)>,
    ) {
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &stmt.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && let Some(addr) = Self::try_extract_load_or_store_address(arguments, true, state)
            && addr.is_frame()
        {
            let width = if *access_width > 0 {
                *access_width
            } else {
                Self::infer_value_byte_width(&arguments[0].ty)
            };
            let write_start = addr.offset;
            let write_width = width.max(1) as i64;
            active.retain(|(start, end, _, _)| {
                !Self::intervals_overlap(
                    *start,
                    (*end - *start).max(1) as i32,
                    write_start,
                    write_width as i32,
                )
            });

            if let SemanticExpressionKind::Local { .. } = &arguments[0].kind
                && let TypeConstraint::ManagedValue {
                    ty: struct_type, ..
                } = &arguments[0].ty
                && let Some(size) = fields.unboxed_instance_size(struct_type, Some(context))
                && size > 0
            {
                active.push((
                    addr.offset,
                    addr.offset + size as i64,
                    Arc::new(arguments[0].clone()),
                    struct_type.clone(),
                ));
            }
            return;
        }

        if let SemanticStatementKind::Assign { target, value } = &stmt.kind
            && let SemanticExpressionKind::Local { .. } = &target.kind
            && let SemanticExpressionKind::Call {
                structure_return: Some(sret),
                ..
            } = &value.kind
            && let TypeConstraint::ManagedValue { ty: sret_type, .. } = &target.ty
            && let Some(sret_addr) = state.try_resolve_address(Some(sret))
            && sret_addr.is_frame()
            && let Some(sret_size) = fields.unboxed_instance_size(sret_type, Some(context))
            && sret_size > 0
        {
            let write_start = sret_addr.offset;
            let write_width = sret_size as i64;
            active.retain(|(start, end, _, _)| {
                !Self::intervals_overlap(
                    *start,
                    (*end - *start).max(1) as i32,
                    write_start,
                    write_width as i32,
                )
            });
            active.push((
                sret_addr.offset,
                sret_addr.offset + sret_size as i64,
                target.clone(),
                sret_type.clone(),
            ));
        }
    }

    fn resolve_nested_field(
        receiver: &Arc<SemanticExpression>,
        owner_type: &TypeKey,
        offset: i64,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 4 || offset < 0 {
            return None;
        }

        if let Some(exact) = fields.find_instance_field(owner_type, offset, Some(context)) {
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: exact.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                exact.ty.clone(),
                evidence.clone(),
            )));
        }

        if let Some(members) = fields.value_type_instance_fields(owner_type, Some(context))
            && !members.is_empty()
        {
            for member in members.iter() {
                if let TypeConstraint::ManagedValue {
                    ty: nested_type, ..
                } = &member.ty
                    && let Some(nested_size) =
                        fields.unboxed_instance_size(nested_type, Some(context))
                    && nested_size > 0
                    && offset >= member.offset as i64
                    && offset < member.offset as i64 + nested_size as i64
                {
                    let nested_receiver = Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        member.ty.clone(),
                        evidence.clone(),
                    ));
                    return Self::resolve_nested_field(
                        &nested_receiver,
                        nested_type,
                        offset - member.offset as i64,
                        fields,
                        context,
                        evidence,
                        depth + 1,
                    );
                }
            }
        }

        None
    }

    fn rewrite_fgs_args(
        args: &[SemanticExpression],
        param_types: &[TypeConstraint],
        state: &JointAnalysisState,
        confirmed: &HashMap<i64, Arc<SemanticExpression>>,
        folded: &Cell<i32>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for i in 0..args.len() {
            let arg_arc = Arc::new(args[i].clone());
            if let Some(frame_off) =
                Self::try_extract_fgs_frame_arg_offset(&arg_arc, &param_types[i], state)
                && let Some(slot_local) = confirmed.get(&frame_off)
            {
                let builder = builder.get_or_insert_with(|| args.to_vec());
                builder[i] = (*Arc::new(SemanticExpression {
                    kind: slot_local.kind.clone(),
                    ty: slot_local.ty.clone(),
                    evidence: args[i].evidence.clone(),
                }))
                .clone();
                folded.set(folded.get() + 1);
            }
        }
        builder.map(Arc::from)
    }

    fn try_extract_fgs_frame_arg_offset(
        arg: &Arc<SemanticExpression>,
        param_type: &TypeConstraint,
        state: &JointAnalysisState,
    ) -> Option<i64> {
        if !Self::is_direct_by_value_scalar_or_small_struct(param_type) {
            return None;
        }

        // 形态 A：直接传入固定栈帧地址 `sp#0 - 84` 或 `num + 220`
        if let Some(direct_addr) = state.try_resolve_address(Some(arg))
            && direct_addr.is_frame()
        {
            return Some(direct_addr.offset);
        }

        // 形态 B：布尔形参位置已被前置趟错包成 `(num + 220) != 0` 或 `(num + 220) == 0`
        if Self::is_bool_type(param_type)
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &arg.kind
            && operator.as_ref() == "!="
        {
            if SemanticConstants::try_int64(right) == Some(0)
                && let Some(lhs_addr) = state.try_resolve_address(Some(left))
                && lhs_addr.is_frame()
            {
                return Some(lhs_addr.offset);
            }
            if SemanticConstants::try_int64(left) == Some(0)
                && let Some(rhs_addr) = state.try_resolve_address(Some(right))
                && rhs_addr.is_frame()
            {
                return Some(rhs_addr.offset);
            }
        }

        None
    }

    fn try_extract_load_or_store_address(
        args: &[SemanticExpression],
        is_store: bool,
        state: &JointAnalysisState,
    ) -> Option<LinearAddress> {
        let base_idx = if is_store { 1 } else { 0 };
        if args.len() <= base_idx {
            return None;
        }
        let base_arc = Arc::new(args[base_idx].clone());
        let base_addr = state.try_resolve_address(Some(&base_arc))?;

        let mut disp = 0i64;
        if args.len() > base_idx + 1 {
            disp = SemanticConstants::try_int64(&args[base_idx + 1])?;
        }

        Some(LinearAddress {
            offset: base_addr.offset + disp,
            ..base_addr
        })
    }

    fn coerce_stored_value_to_slot_type(
        value: &Arc<SemanticExpression>,
        slot_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if Self::is_bool_type(slot_type)
            && let Some(int_const) = SemanticConstants::try_int64(value)
        {
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Bool(int_const != 0),
                    written_to_register: false,
                },
                slot_type.clone(),
                evidence.clone(),
            ));
        }
        value.clone()
    }

    fn is_direct_by_value_scalar_or_small_struct(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer {
                width: 1 | 8 | 16 | 32 | 64,
                ..
            } => true,
            TypeConstraint::Float { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => {
                !(ty.namespace.as_ref() == "System"
                    && matches!(ty.name.as_ref(), "IntPtr" | "UIntPtr"))
                    && ty.namespace.as_ref() == "System"
                    && matches!(
                        ty.name.as_ref(),
                        "Boolean"
                            | "Byte"
                            | "SByte"
                            | "Int16"
                            | "UInt16"
                            | "Int32"
                            | "UInt32"
                            | "Int64"
                            | "UInt64"
                            | "Single"
                            | "Double"
                            | "Char"
                    )
            }
            _ => false,
        }
    }

    fn is_bool_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
    }

    fn same_scalar_kind(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        (Self::is_bool_type(left) && Self::is_bool_type(right))
            || matches!((left, right),
                (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) if a == b)
            || matches!((left, right),
                (TypeConstraint::Integer { width: a, .. }, TypeConstraint::Integer { width: b, .. }) if a == b)
    }

    fn infer_value_byte_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } => ((width + 7) / 8).max(1),
            TypeConstraint::Float { width, .. } => (width / 8).max(4),
            TypeConstraint::ManagedValue { ty, .. } => {
                if ty.namespace.as_ref() != "System" {
                    return 8;
                }
                match ty.name.as_ref() {
                    "Boolean" | "Byte" | "SByte" => 1,
                    "Int16" | "UInt16" | "Char" => 2,
                    "Int32" | "UInt32" | "Single" => 4,
                    _ => 8,
                }
            }
            _ => 8,
        }
    }

    fn build_type_constraint(
        ty: &TypeKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        if fields.is_some_and(|f| f.is_value_type(ty, Some(context)) == Some(false)) {
            TypeConstraint::ManagedReference {
                ty: Some(ty.clone()),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            }
        }
    }

    fn next_fresh_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 10000i32;
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(stmt) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && *id >= max
                    {
                        max = id + 1;
                    }
                }
            }
        }
        max
    }
}
