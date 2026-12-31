//! Port of `Khymics.Decompiler/Semantics/JointSolver/BitSliceRegisterLattice.cs`.
//!
//! 位切片寄存器与小结构体格（Phase 2C）：
//! 1. 标量 `load.compound_part(scalar, 0)` 归约：当源表达式已归约为 32/64 位标量或引用
//!    （不再是未解开的宽读令牌）时，位切片 `[0, width)` 恒等于源本身。
//! 2. 打包 `Nullable<T>` 精确位切片投影：当 64 位寄存器中打包的 `Nullable<float>` / `Nullable<int>`
//!    直接参与浮点取负或算术运算时，按字段布局精确投影高 32 位 `value` 字段，
//!    防止错投偏移 0 的 `bool hasValue`。
//! 3. 单不动点耦合编排：统一调度寄存器值构造、位切片字段投影、移位字段提取与首寄存器字投影。
//!
//! 第 1 步完整实现于 `fold_scalar_compound_parts_and_packed_nullable_slices`。
//! 跨族调用（F6 RegisterValueConstructionFolding / RegisterWordFieldFolding /
//! FirstRegisterWordFolding / FloatClampFolding、F1 LocalTypeUnification、F8 DeadLocalElimination）
//! 按 C# 签名登记在报告。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticIntrinsicKind, SemanticMethod, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct BitSliceRegisterLattice;

impl BitSliceRegisterLattice {
    pub fn apply(
        method: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
        include_first_word: bool,
        has_new_register_returns: bool,
    ) -> (SemanticMethod, i32) {
        let mut current = method.clone();
        let mut total_folded = 0i32;

        // 第 1 步：归约已标量化的 load.compound_part(scalar, 0) 与打包 Nullable<T> 的算术位切片投影（严格幂等）
        let (cleaned, clean_folded) =
            Self::fold_scalar_compound_parts_and_packed_nullable_slices(&current, fields);
        if clean_folded > 0 {
            current = cleaned;
            total_folded += clean_folded;
        }

        let Some(fields) = fields else {
            return (current, total_folded);
        };

        // 第 2 步：仅当本轮新接回了调用结果寄存器/第二返回字时，对新暴露的寄存器字跑构造与位切片字段投影，
        // 绝不对已定型的打包小结构体（如 WorldSystem<T>.AreaIndexes / Range）盲目重复二次投影。
        if has_new_register_returns {
            let constructed =
                super::register_value_construction_folding::RegisterValueConstructionFolding::apply(
                    current.clone(),
                    Some(fields),
                );
            let projected = super::register_word_field_folding::RegisterWordFieldFolding::apply(
                constructed.method,
                Some(fields),
            );
            let lane_delta = constructed.folded + projected.folded;
            if lane_delta > 0 {
                current =
                    super::dead_local_elimination::DeadLocalElimination::apply(projected.method);
                total_folded += lane_delta;
            }
        }

        // 第 3 步：首寄存器字投影 + 掩码切片提取（仅在主联立轮执行一次）
        if include_first_word {
            // 先修正打包 Nullable<float>/Nullable<int> 在算术位置上的高半字投影，防止 FirstRegisterWordFolding 错投偏移 0 的 hasValue。
            let (guarded, guard_folded) =
                Self::fold_scalar_compound_parts_and_packed_nullable_slices(&current, Some(fields));
            if guard_folded > 0 {
                current = guarded;
                total_folded += guard_folded;
            }

            let first_result = super::first_register_word_folding::FirstRegisterWordFolding::apply(
                current.clone(),
                Some(fields),
            );
            if first_result.folded > 0 {
                let clamped =
                    super::float_clamp_folding::FloatClampFolding::apply(first_result.method, true);
                current =
                    super::dead_local_elimination::DeadLocalElimination::apply(clamped.method);
                total_folded += first_result.folded;

                // 接收者从整颗值类型投影到首引用字段后，仅当仍存在 load.register_lane 时再做一次字段投影。
                if Self::has_register_lane_load(&current) {
                    let projected_after =
                        super::register_word_field_folding::RegisterWordFieldFolding::apply(
                            current.clone(),
                            Some(fields),
                        );
                    if projected_after.folded > 0 {
                        current = super::dead_local_elimination::DeadLocalElimination::apply(
                            projected_after.method,
                        );
                        total_folded += projected_after.folded;
                    }
                }
            }

            // NOTE(port): `RegisterWordFieldFolding.FoldMaskedFields` 在 F6 文件中 deferred 未落地，
            // 本地恒等占位（不伪造掩码投影）。
            let masked =
                super::register_word_field_folding::RegisterWordFieldFolding::fold_masked_fields(
                    current.clone(),
                    Some(fields),
                );
            if masked.folded > 0 {
                let solved =
                    super::local_type_unification::LocalTypeUnification::apply(masked.method);
                current = solved.method;
                total_folded += masked.folded;
            }
        }

        (current, total_folded)
    }

    fn has_register_lane_load(method: &SemanticMethod) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind
                        && name.as_ref() == "load.register_lane"
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// 纯局部规则：
    /// 1) `load.compound_part(expr, 0)` 当 `expr` 是已定型的标量/引用（且不是未解开 `load.compound` 令牌）时直接归约成 `expr`。
    /// 2) 打包 `Nullable<T>` 直接出现在浮点/数值一元或二元运算中时投影到其 `value` 字段而非偏移 0 的 `hasValue`。
    pub fn fold_scalar_compound_parts_and_packed_nullable_slices(
        method: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let definitions = SemanticDefinitions::collect(method);
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);

        // 收集所有被 load.compound 定义的令牌局部 ID（不能盲目把真正的 128 位 ldp 令牌归约掉）
        let mut compound_token_locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && value.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadCompound)
                {
                    compound_token_locals.insert(*id);
                }
            }
        }

        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for stmt in block.statements.iter() {
                let before = folded.get();
                let next = SemanticExpressionRewrite::statement(
                    stmt,
                    &|expr| {
                        Self::rewrite_step1(
                            expr,
                            fields,
                            &context,
                            &definitions,
                            &compound_token_locals,
                            &folded,
                        )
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

    fn rewrite_step1(
        expr: Arc<SemanticExpression>,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        compound_token_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // 规则 1：load.compound_part(scalar, 0) -> scalar
        if expr.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadCompoundPart)
            && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expr.kind
            && arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
            && Self::is_already_scalar_value(
                &arguments[0],
                compound_token_locals,
                definitions,
                fields,
                context,
            )
        {
            folded.set(folded.get() + 1);
            return Arc::new(arguments[0].clone());
        }

        // 规则 1b：load.compound_part(owner.field, k)（k >= 1）按精确字节步长查找紧邻第 k 个同宽字段。
        if let Some(fields) = fields
            && expr.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadCompoundPart)
            && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expr.kind
            && arguments.len() >= 2
            && let Some(lane_delta) = SemanticConstants::try_int64(&arguments[1])
            && (1..=8).contains(&lane_delta)
            && let Some(adjacent_field) = Self::try_resolve_adjacent_compound_field(
                &arguments[0],
                lane_delta as i32,
                &expr.evidence,
                definitions,
                fields,
                context,
            )
        {
            folded.set(folded.get() + 1);
            return adjacent_field;
        }

        // 规则 2：一元浮点/算术取负作用在打包的 Nullable<float>/Nullable<int> 上 -> -(nullable.value)
        if let Some(fields) = fields
            && let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
            && matches!(operator.as_ref(), "-" | "+")
            && let Some(projected) = Self::try_project_nullable_payload_for_arithmetic(
                operand, &expr.ty, fields, context,
            )
        {
            folded.set(folded.get() + 1);
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: projected,
                },
                ty: expr.ty.clone(),
                evidence: expr.evidence.clone(),
            });
        }

        // 规则 3：浮点二元算术作用在打包的 Nullable<float> 上 -> nullable.value op rhs
        if let Some(fields) = fields
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expr.kind
            && matches!(
                operator.as_ref(),
                "+" | "-" | "*" | "/" | "<" | "<=" | ">" | ">="
            )
            && (matches!(expr.ty, TypeConstraint::Float { .. })
                || matches!(left.ty, TypeConstraint::Float { .. })
                || matches!(right.ty, TypeConstraint::Float { .. }))
        {
            let expected: &TypeConstraint = if matches!(expr.ty, TypeConstraint::Float { .. }) {
                &expr.ty
            } else if matches!(left.ty, TypeConstraint::Float { .. }) {
                &left.ty
            } else {
                &right.ty
            };
            let next_left =
                Self::try_project_nullable_payload_for_arithmetic(left, expected, fields, context)
                    .unwrap_or_else(|| left.clone());
            let next_right =
                Self::try_project_nullable_payload_for_arithmetic(right, expected, fields, context)
                    .unwrap_or_else(|| right.clone());
            if next_left != *left || next_right != *right {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: next_left,
                        right: next_right,
                    },
                    ty: expr.ty.clone(),
                    evidence: expr.evidence.clone(),
                });
            }
        }

        expr
    }

    fn is_already_scalar_value(
        source: &SemanticExpression,
        compound_token_locals: &HashSet<i32>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        fields: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        if source.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadCompound) {
            return false;
        }

        if let SemanticExpressionKind::Local { id, .. } = &source.kind {
            if compound_token_locals.contains(id) {
                return false;
            }
            if let Some(def) = definitions.get(id)
                && def.intrinsic_kind() == Some(SemanticIntrinsicKind::LoadCompound)
            {
                return false;
            }
        }

        match &source.ty {
            TypeConstraint::Integer { width, .. } => *width > 0 && *width <= 64,
            TypeConstraint::Float { width: 32 | 64, .. } => true,
            TypeConstraint::ManagedReference { .. } => true,
            TypeConstraint::ManagedValue { ty: val_type, .. } => {
                fields
                    .and_then(|f| f.unboxed_instance_size(val_type, Some(context)))
                    .is_some_and(|size| size > 0 && size <= 4)
                    || (val_type.namespace.as_ref() == "System"
                        && matches!(
                            val_type.name.as_ref(),
                            "Boolean"
                                | "Byte"
                                | "SByte"
                                | "Int16"
                                | "UInt16"
                                | "Int32"
                                | "UInt32"
                                | "Single"
                                | "Char"
                        ))
            }
            _ => false,
        }
    }

    fn try_project_nullable_payload_for_arithmetic(
        operand: &SemanticExpression,
        expected_type: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue {
            ty: nullable_type, ..
        } = &operand.ty
        else {
            return None;
        };
        if nullable_type.namespace.as_ref() != "System"
            || nullable_type.name.as_ref() != "Nullable`1"
            || nullable_type.arguments().len() != 1
        {
            return None;
        }

        // 只在期望类型为浮点或数值类型（绝非 bool）时将 Nullable<T> 投影到其 value 字段
        let expects_float = matches!(expected_type, TypeConstraint::Float { .. });
        let expects_numeric_int = matches!(
            expected_type,
            TypeConstraint::Integer { width, .. } if *width >= 8
        );
        if !expects_float && !expects_numeric_int {
            return None;
        }

        // 查找 Nullable<T> 中偏移 > 0 且类型与预期兼容的负载字段
        if let Some(members) = fields.value_type_instance_fields(nullable_type, Some(context))
            && !members.is_empty()
        {
            for member in members.iter() {
                if member.offset <= 0 {
                    continue;
                }
                if expects_float && matches!(member.ty, TypeConstraint::Float { .. }) {
                    return Some(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(Arc::new(operand.clone())),
                            is_static: false,
                        },
                        member.ty.clone(),
                        operand.evidence.clone(),
                    )));
                }
                if expects_numeric_int
                    && matches!(&member.ty, TypeConstraint::Integer { width, .. } if *width >= 8)
                {
                    return Some(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(Arc::new(operand.clone())),
                            is_static: false,
                        },
                        member.ty.clone(),
                        operand.evidence.clone(),
                    )));
                }
            }
        }

        // 若测试桩只注册了 FindInstanceField 偏移 4 且负载为 float/int
        if let Some(at_four) = fields.find_instance_field(nullable_type, 4, Some(context))
            && ((expects_float && matches!(at_four.ty, TypeConstraint::Float { .. }))
                || (expects_numeric_int
                    && matches!(&at_four.ty, TypeConstraint::Integer { width, .. } if *width >= 8)))
        {
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: at_four.key.clone(),
                    receiver: Some(Arc::new(operand.clone())),
                    is_static: false,
                },
                at_four.ty.clone(),
                operand.evidence.clone(),
            )));
        }

        None
    }

    /// 当宽寄存器/打包字段的第 0 路已被定型为具体标量字段（如 `target.TargetColor.b`），
    /// 同一包的第 `lane_delta` 路按精确字节步长映射至宿主类型的紧邻第 `lane_delta` 个同宽字段。
    fn try_resolve_adjacent_compound_field(
        source: &SemanticExpression,
        lane_delta: i32,
        evidence: &khymics_core::evidence::EvidenceSet,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut resolved = Arc::new(source.clone());
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &resolved.kind
                && let Some(def) = definitions.get(id)
            {
                resolved = def.clone();
            } else {
                break;
            }
        }

        let SemanticExpressionKind::Field {
            key: base_key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &resolved.kind
        else {
            return None;
        };

        let owner_type: TypeKey = match &receiver.ty {
            TypeConstraint::ManagedValue { ty: v, .. } => v.clone(),
            TypeConstraint::ManagedReference { ty: Some(r), .. } => r.clone(),
            _ => base_key.declaring_type.clone(),
        };
        if owner_type.name.is_empty() {
            return None;
        }

        let adjacent = fields.find_adjacent_instance_field(
            &owner_type,
            &base_key.name,
            lane_delta,
            Some(context),
        )?;
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: adjacent.key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            adjacent.ty.clone(),
            evidence.clone(),
        )))
    }
}
