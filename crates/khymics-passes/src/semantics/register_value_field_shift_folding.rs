//! Port of `Khymics.Decompiler/Semantics/RegisterValueFieldShiftFolding.cs`.
//!
//! 不超过 16 字节的值类型按值装在通用寄存器里时，前 8 字节就是那颗寄存器的值。
//! 源码读它的一个字段，机器码是 `lsr x8, x0, #32`（或 `asr`）：右移 8k 位之后恰好只剩偏移 k 处那个字段（k + 字段宽 = 8）。
//! 这时 `v >> 8k` 就是 `v.field`。字段不在边界上、或移位后还混着别的字段（k + 宽 ≠ 8），保持不动。
//! 同理，标量 `fneg s0` 只读 s 寄存器的最低 lane：结果是 32 位 float、操作数却是整颗 HFA 值时，取反的是它的首分量 `-v.x`。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::CallDispatch;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::register_lanes::{LANE_BYTES, RegisterLanes};
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    IInstanceFieldLookup, InstanceFieldBinding, ValueTypeField, is_primitive_value_type,
};
use super::value_image_decoding::ValueImageDecoding;

/// C# `record RegisterValueFieldShiftFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct RegisterValueFieldShiftFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct RegisterValueFieldShiftFolding;

impl RegisterValueFieldShiftFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> RegisterValueFieldShiftFoldingResult {
        let Some(lookup) = lookup else {
            return RegisterValueFieldShiftFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let retyped_locals: RefCell<HashMap<i32, TypeConstraint>> = RefCell::new(HashMap::new());
        let folded = Cell::new(0i32);

        let result = SemanticExpressionMap::map_method(&method, &|expression| {
            Self::rewrite(
                &expression,
                lookup,
                &context,
                &definitions,
                &retyped_locals,
                &folded,
            )
        });

        // 1) 窄目标赋值本身也是隐式截断（`buffer[i] = value >>u 8` 在语义 IR 里没有外层 truncate 节点）。
        // 2) 位掩码多字段比较展开为逐字段比较。
        // 3) 条件分支条件是 LeadingBool 字段的取反/比较时改成字段访问。
        let mut rewritten_blocks: indexmap::IndexMap<i32, SemanticBlock> =
            indexmap::IndexMap::new();
        let assign_definitions = if folded.get() == 0 {
            definitions.clone()
        } else {
            SemanticDefinitions::collect(&result)
        };
        let mut next_local = Self::next_local_id(&result);
        for block in &result.blocks {
            let mut out_statements: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let mut current_stmt = statement.clone();

                if let SemanticStatementKind::Assign { target, value } = &current_stmt.kind
                    && matches!(
                        &target.ty,
                        TypeConstraint::Integer {
                            width: 8 | 16 | 32,
                            ..
                        }
                    )
                {
                    let target_int = target.ty.clone();
                    let evidence = current_stmt.evidence.clone();
                    if let Some(narrowed) = Self::try_truncated_slice(
                        value,
                        &target_int,
                        &assign_definitions,
                        &retyped_locals,
                        lookup,
                        &context,
                        &evidence,
                        &|operand| {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Unary {
                                    operator: Arc::from("truncate"),
                                    operand,
                                },
                                ty: target_int.clone(),
                                evidence: evidence.clone(),
                            })
                        },
                    ) {
                        current_stmt = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: narrowed,
                            },
                            evidence: evidence.clone(),
                        };
                        block_changed = true;
                        folded.set(folded.get() + 1);
                    }
                }

                if let SemanticStatementKind::ConditionalBranch { condition, .. } =
                    &current_stmt.kind
                    && let Some((cond_owner, cond_whole)) = Self::whole_value_view(
                        &Self::peel_integer_conversion(condition),
                        &assign_definitions,
                        &retyped_locals,
                        lookup,
                        &context,
                    )
                    .and_then(|whole| Self::managed_owner(&whole.ty).map(|owner| (owner, whole)))
                    && let Some(cond_head) = Self::leading_bool_field(&cond_owner, lookup, &context)
                {
                    let condition_expr = Self::access_field(
                        &cond_whole,
                        &cond_owner,
                        &cond_head,
                        &current_stmt.evidence,
                    );
                    if let SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } = &current_stmt.kind
                    {
                        current_stmt = SemanticStatement {
                            kind: SemanticStatementKind::ConditionalBranch {
                                condition: condition_expr,
                                true_block: *true_block,
                                false_block: *false_block,
                            },
                            evidence: current_stmt.evidence.clone(),
                        };
                        block_changed = true;
                        folded.set(folded.get() + 1);
                    }
                }

                let hoisted_prefix: Vec<SemanticStatement>;
                let masked_cmp_stmt = {
                    let next_local_cell = Cell::new(next_local);
                    let hs: RefCell<Vec<SemanticStatement>> = RefCell::new(Vec::new());
                    let mapped = SemanticExpressionMap::map_statement(&current_stmt, &|expr| {
                        if let SemanticExpressionKind::Binary { operator, .. } = &expr.kind
                            && matches!(operator.as_ref(), "==" | "!=")
                        {
                            let mut hoisted = hs.borrow_mut();
                            let mut nl = next_local_cell.get();
                            let decomposed = Self::try_masked_multi_field_equality(
                                &expr,
                                &assign_definitions,
                                &retyped_locals,
                                lookup,
                                &context,
                                &mut hoisted,
                                &mut nl,
                            );
                            next_local_cell.set(nl);
                            if let Some(decomposed) = decomposed {
                                folded.set(folded.get() + 1);
                                return decomposed;
                            }
                        }
                        expr.clone()
                    });
                    next_local = next_local_cell.get();
                    hoisted_prefix = hs.into_inner();
                    mapped
                };
                if !hoisted_prefix.is_empty() || masked_cmp_stmt != current_stmt {
                    block_changed = true;
                    out_statements.extend(hoisted_prefix);
                    out_statements.push(masked_cmp_stmt);
                } else {
                    out_statements.push(current_stmt);
                }
            }
            if block_changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(out_statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let mut final_method = if rewritten_blocks.is_empty() {
            result
        } else {
            SemanticReachability::keep_reachable(&result, &rewritten_blocks)
        };

        if !retyped_locals.borrow().is_empty() {
            final_method = Self::retype_folded_value_locals(final_method, &retyped_locals.borrow());
        }

        RegisterValueFieldShiftFoldingResult {
            method: if folded.get() == 0 {
                method
            } else {
                final_method
            },
            folded: folded.get(),
        }
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        retyped_locals: &RefCell<HashMap<i32, TypeConstraint>>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        // fneg 只读 s 寄存器最低 lane：结果是 float、操作数却是整颗 HFA 值时，取反的是首分量。
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(operator.as_ref(), "-" | "-f")
            && matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
        {
            let operand_type = match &operand.kind {
                SemanticExpressionKind::Local { id, .. } => definitions
                    .get(id)
                    .map(|defined| defined.ty.clone())
                    .unwrap_or_else(|| operand.ty.clone()),
                _ => operand.ty.clone(),
            };
            if let TypeConstraint::ManagedValue { ty: hfa, .. } = &operand_type
                && lookup.is_value_type(hfa, Some(context)) == Some(true)
                && let Some(lane) = lookup.find_instance_field(hfa, 0, Some(context))
                && matches!(&lane.ty, TypeConstraint::Float { width: 32, .. })
            {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: lane.key.clone(),
                                receiver: Some(operand.clone()),
                                is_static: false,
                            },
                            ty: lane.ty.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                    },
                    ty: lane.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            return expression.clone();
        }

        // 对 ≤8 字节含偏移 0 布尔字段的结构体直接做逻辑非。
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "!"
        {
            let peeled = Self::peel_integer_conversion(operand);
            if let Some(whole) =
                Self::whole_value_view(&peeled, definitions, &retyped_locals, lookup, context)
                && let Some(owner) = Self::managed_owner(&whole.ty)
                && let Some(head) = Self::leading_bool_field(&owner, lookup, context)
            {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Self::access_field(&whole, &owner, &head, &expression.evidence),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            return expression.clone();
        }

        // `scvtf s0, w0`：把 ≤8 字节结构体低 32 位整数字段直接转 float/double。
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "float_convert"
            && matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
        {
            let peeled = Self::peel_integer_conversion(operand);
            if let Some(whole) =
                Self::whole_value_view(&peeled, definitions, &retyped_locals, lookup, context)
                && let Some(owner) = Self::managed_owner(&whole.ty)
                && !is_primitive_value_type(&owner)
                && lookup.is_value_type(&owner, Some(context)) == Some(true)
                && lookup
                    .unboxed_instance_size(&owner, Some(context))
                    .is_some_and(|size| size > 0 && size <= 8)
                && !lookup
                    .value_type_instance_fields(&owner, Some(context))
                    .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields))
                && let Some(head) = lookup.find_instance_field(&owner, 0, Some(context))
                && matches!(&head.ty, TypeConstraint::Integer { width: 32, .. })
            {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Self::access_field(&whole, &owner, &head, &expression.evidence),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            return expression.clone();
        }

        // 9–16 字节两寄存器：`lane(v, k) >> 8j` 剩下偏移 8k+j 处那个字段（j + 字段宽 = 8）。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
            && let Some((aggregate, word)) = RegisterLanes::try_load_lane(left)
        {
            if let TypeConstraint::ManagedValue { ty: pair, .. } = &aggregate.ty
                && let Some(lane_bits) = SemanticConstants::try_int64(right)
                && lane_bits > 0
                && lane_bits % 8 == 0
                && lane_bits < 64
                && lookup.is_value_type(pair, Some(context)) == Some(true)
                && lookup
                    .unboxed_instance_size(pair, Some(context))
                    .is_some_and(|size| size > LANE_BYTES && size <= 2 * LANE_BYTES)
                && let Some(lane_field) = lookup.find_instance_field(
                    pair,
                    (word * LANE_BYTES + (lane_bits / 8) as i32) as i64,
                    Some(context),
                )
                && let Some(lane_width) = Self::field_bytes(&lane_field.ty, lookup, context)
                && (lane_bits / 8) + lane_width as i64 == LANE_BYTES as i64
            {
                folded.set(folded.get() + 1);
                return Self::preserve_shift_signedness(
                    &Self::access_field(&aggregate, pair, &lane_field, &expression.evidence),
                    operator,
                    &lane_field.ty,
                    &expression.ty,
                    &expression.evidence,
                );
            }
        }

        // `v & b`，b 只能是 0 / 1：AND 之后只剩第 0 位，就是 v 偏移 0 处那个单字节字段。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "&"
        {
            if let Some((packed_value, packed_on_left)) =
                if Self::is_zero_or_one(right, definitions, 0) {
                    Some((left.clone(), true))
                } else if Self::is_zero_or_one(left, definitions, 0) {
                    Some((right.clone(), false))
                } else {
                    None
                }
            {
                let peeled = Self::peel_integer_conversion(&packed_value);
                if let Some(whole) =
                    Self::whole_value_view(&peeled, definitions, &retyped_locals, lookup, context)
                    && let Some(small) = Self::managed_owner(&whole.ty)
                    && lookup.is_value_type(&small, Some(context)) == Some(true)
                    && lookup
                        .unboxed_instance_size(&small, Some(context))
                        .is_some_and(|size| size <= 8)
                    && let Some(head) = lookup.find_instance_field(&small, 0, Some(context))
                    && matches!(&head.ty, TypeConstraint::Integer { width: 1 | 8, .. })
                {
                    folded.set(folded.get() + 1);
                    let head_field =
                        Self::access_field(&whole, &small, &head, &expression.evidence);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: if packed_on_left {
                                head_field.clone()
                            } else {
                                left.clone()
                            },
                            right: if packed_on_left {
                                right.clone()
                            } else {
                                head_field
                            },
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
        }

        // ≤8 字节的值装在一个寄存器里，按掩码取中间的字段。
        if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
            && operator.as_ref() == "&"
            && let Some(masked_field) =
                Self::masked_field(expression, lookup, context, definitions, &retyped_locals)
        {
            folded.set(folded.get() + 1);
            return masked_field;
        }

        // 两个 int 的值类型在 x 寄存器里相加：`(a + (b & 高半掩码)) >> 32` 是 `a.y + b.y`。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
            && SemanticConstants::try_int64(right) == Some(32)
            && let SemanticExpressionKind::Binary {
                operator: add_op,
                left: add_left,
                right: add_right,
            } = &left.kind
            && add_op.as_ref() == "+"
        {
            let pair = if let Some(cleared) = Self::is_high_half(add_right) {
                Some((add_left.clone(), cleared))
            } else if let Some(cleared) = Self::is_high_half(add_left) {
                Some((add_right.clone(), cleared))
            } else {
                None
            };
            if let Some((whole, other)) = pair
                && let Some(high_whole) = Self::high_field(&whole, lookup, context)
                && let Some(high_other) = Self::high_field(&other, lookup, context)
            {
                folded.set(folded.get() + 1);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: high_whole.clone(),
                        right: high_other,
                    },
                    ty: high_whole.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }

        // 位异或对右移的分配律：`(a ^ b) >> 8k == (a >> 8k) ^ (b >> 8k)`。
        if let SemanticExpressionKind::Binary {
            operator,
            left: xor_left_raw,
            right: xor_shift_arg,
        } = &expression.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
        {
            let peeled_left = Self::peel_integer_conversion(xor_left_raw);
            if let SemanticExpressionKind::Binary {
                operator: xor_op,
                left: xor_a,
                right: xor_b,
            } = &peeled_left.kind
                && xor_op.as_ref() == "^"
                && let Some(xor_bits) = SemanticConstants::try_int64(xor_shift_arg)
                && xor_bits > 0
                && xor_bits % 8 == 0
                && xor_bits < 64
            {
                let whole_a = Self::whole_value_view(
                    &Self::peel_integer_conversion(xor_a),
                    definitions,
                    &retyped_locals,
                    lookup,
                    context,
                );
                let whole_b = Self::whole_value_view(
                    &Self::peel_integer_conversion(xor_b),
                    definitions,
                    &retyped_locals,
                    lookup,
                    context,
                );
                if let (Some(whole_a), Some(whole_b)) = (whole_a, whole_b)
                    && let (Some(owner_a), Some(owner_b)) = (
                        Self::managed_owner(&whole_a.ty),
                        Self::managed_owner(&whole_b.ty),
                    )
                    && TypeKey::same_definition(&owner_a, &owner_b)
                    && lookup.is_value_type(&owner_a, Some(context)) == Some(true)
                    && let Some(xor_size) = lookup.unboxed_instance_size(&owner_a, Some(context))
                    && xor_size > 0
                    && xor_size <= 8
                {
                    let xor_offset = xor_bits / 8;
                    let xor_remaining = (xor_size as i64 - xor_offset) as i32;
                    if xor_remaining > 0
                        && let Some(xor_field) =
                            Self::field_at(&owner_a, xor_offset, xor_remaining, lookup, context)
                        && let Some(xor_width) = Self::field_bytes(&xor_field.ty, lookup, context)
                        && (xor_offset + xor_width as i64 == LANE_BYTES as i64
                            || xor_offset + xor_width as i64 == xor_size as i64)
                    {
                        folded.set(folded.get() + 1);
                        let xor_expr = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("^"),
                                left: Self::access_field(
                                    &whole_a,
                                    &owner_a,
                                    &xor_field,
                                    &expression.evidence,
                                ),
                                right: Self::access_field(
                                    &whole_b,
                                    &owner_b,
                                    &xor_field,
                                    &expression.evidence,
                                ),
                            },
                            ty: xor_field.ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                        return Self::preserve_shift_signedness(
                            &xor_expr,
                            operator,
                            &xor_field.ty,
                            &expression.ty,
                            &expression.evidence,
                        );
                    }
                }
            }
        }

        // 截断到一个字节 / 半字 / 32 位字。
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "truncate" | "cast" | "int_convert" | "uint_convert"
            )
            && matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    width: 8 | 16 | 32,
                    ..
                }
            )
        {
            let narrow_ty = expression.ty.clone();
            let evidence = expression.evidence.clone();
            if let Some(sliced) = Self::try_truncated_slice(
                operand,
                &narrow_ty,
                definitions,
                &retyped_locals,
                lookup,
                context,
                &evidence,
                &|new_operand| {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: evidence.clone(),
                    })
                },
            ) {
                folded.set(folded.get() + 1);
                return sliced;
            }
        }

        // 右移恰好只剩偏移处那个字段。
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return expression.clone();
        };
        if !matches!(operator.as_ref(), ">>u" | ">>") {
            return expression.clone();
        }
        let Some(whole) = Self::whole_value_view(
            &Self::peel_integer_conversion(left),
            definitions,
            &retyped_locals,
            lookup,
            context,
        ) else {
            return expression.clone();
        };
        let Some(owner) = Self::managed_owner(&whole.ty) else {
            return expression.clone();
        };
        let Some(bits) = SemanticConstants::try_int64(right) else {
            return expression.clone();
        };
        if bits <= 0
            || bits % 8 != 0
            || bits >= 64
            || lookup.is_value_type(&owner, Some(context)) != Some(true)
        {
            return expression.clone();
        }
        let Some(size) = lookup.unboxed_instance_size(&owner, Some(context)) else {
            return expression.clone();
        };
        if size > 16 {
            return expression.clone();
        }
        let offset = bits / 8;
        // 右移之后剩下的必须只有这一个字段：它顶到寄存器的 8 字节，或（≤8 字节的值）顶到值本身的末尾。
        let remaining = if size <= 8 {
            size as i64 - offset
        } else {
            8 - offset
        };
        if remaining <= 0 {
            return expression.clone();
        }
        let Some(field) = Self::field_at(&owner, offset, remaining as i32, lookup, context) else {
            return expression.clone();
        };
        let Some(width) = Self::field_bytes(&field.ty, lookup, context) else {
            return expression.clone();
        };
        if offset + width as i64 != 8 && !(size <= 8 && offset + width as i64 == size as i64) {
            return expression.clone();
        }

        folded.set(folded.get() + 1);
        Self::preserve_shift_signedness(
            &Self::access_field(&whole, &owner, &field, &expression.evidence),
            operator,
            &field.ty,
            &expression.ty,
            &expression.evidence,
        )
    }

    /// `v & 0xFFFFFFFF00000000`：只留高半的 v。
    fn is_high_half(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if SemanticConstants::try_int64(left) == Some(0xFFFF_FFFF_0000_0000u64 as i64) {
            return Some(right.clone());
        }
        if SemanticConstants::try_int64(right) == Some(0xFFFF_FFFF_0000_0000u64 as i64) {
            return Some(left.clone());
        }
        None
    }

    /// ≤8 字节的值类型上偏移 4 处那个正好 4 字节的整数字段。
    fn high_field(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if lookup.is_value_type(owner, Some(context)) != Some(true)
            || lookup.unboxed_instance_size(owner, Some(context)) != Some(8)
        {
            return None;
        }
        let field = lookup.find_instance_field(owner, 4, Some(context))?;
        if !matches!(&field.ty, TypeConstraint::Integer { width: 32, .. }) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(value.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: value.evidence.clone(),
        }))
    }

    fn leading_bool_field(
        owner: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if is_primitive_value_type(owner)
            || lookup.is_value_type(owner, Some(context)) != Some(true)
            || !lookup
                .unboxed_instance_size(owner, Some(context))
                .is_some_and(|size| size > 0 && size <= 8)
        {
            return None;
        }
        if lookup
            .value_type_instance_fields(owner, Some(context))
            .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields))
        {
            return None;
        }
        let head = lookup.find_instance_field(owner, 0, Some(context))?;
        let bool_typed = matches!(&head.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(&head.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean");
        bool_typed.then_some(head)
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for local in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind
                        && *id < khymics_core::ir::SemanticLocalRenumbering::NESTED_BASE
                        && *id >= max
                    {
                        max = *id + 1;
                    }
                }
            }
        }
        max
    }

    /// 若经由 WholeValueView 穿透的单赋值局部在字段移位/掩码折叠之后已不再残留任何原始整数运算读，
    /// 则把该局部的定义和全部出现统一改回 val T，彻底消除冗余的 ToPointer。
    fn retype_folded_value_locals(
        method: SemanticMethod,
        candidates: &HashMap<i32, TypeConstraint>,
    ) -> SemanticMethod {
        let mut unsafe_locals: HashSet<i32> = HashSet::new();
        fn scan_node(
            expr: &Arc<SemanticExpression>,
            parent_is_safe: bool,
            candidates: &HashMap<i32, TypeConstraint>,
            unsafe_locals: &mut HashSet<i32>,
        ) {
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id) => {
                    if !parent_is_safe {
                        unsafe_locals.insert(*id);
                    }
                }
                SemanticExpressionKind::Field {
                    receiver: Some(recv),
                    is_static: false,
                    ..
                } => scan_node(recv, true, candidates, unsafe_locals),
                SemanticExpressionKind::Call {
                    receiver: Some(call_recv),
                    arguments,
                    parameter_types,
                    ..
                } => {
                    scan_node(call_recv, true, candidates, unsafe_locals);
                    for (i, arg) in arguments.iter().enumerate() {
                        let param_is_managed = !parameter_types.is_empty()
                            && i < parameter_types.len()
                            && matches!(&parameter_types[i], TypeConstraint::ManagedValue { .. });
                        scan_node(
                            &Arc::new(arg.clone()),
                            param_is_managed,
                            candidates,
                            unsafe_locals,
                        );
                    }
                }
                _ => {
                    for child in SemanticExpressionWalk::children(expr) {
                        scan_node(&child, false, candidates, unsafe_locals);
                    }
                }
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                let candidate_root = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) => {
                        Some(value.clone())
                    }
                    _ => None,
                };
                if let Some(root) = candidate_root {
                    scan_node(&root, false, candidates, &mut unsafe_locals);
                    continue;
                }
                for expr in SemanticExpressionWalk::roots(statement) {
                    scan_node(&expr, false, candidates, &mut unsafe_locals);
                }
            }
        }

        let safe: HashMap<i32, TypeConstraint> = candidates
            .iter()
            .filter(|(id, _)| !unsafe_locals.contains(id))
            .map(|(id, ty)| (*id, ty.clone()))
            .collect();
        if safe.is_empty() {
            return method;
        }

        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let mut current = statement.clone();
                if let SemanticStatementKind::Assign { target, value } = &current.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(managed) = safe.get(id)
                {
                    let peeled = Self::peel_integer_conversion(value);
                    if let TypeConstraint::ManagedValue { ty: rhs_type, .. } = &peeled.ty
                        && let TypeConstraint::ManagedValue { ty: managed_ty, .. } = managed
                        && TypeKey::same_definition(rhs_type, managed_ty)
                    {
                        let mut new_target = SemanticExpression {
                            kind: target.kind.clone(),
                            ty: target.ty.clone(),
                            evidence: target.evidence.clone(),
                        };
                        new_target.ty = managed.clone();
                        current = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(new_target),
                                value: peeled,
                            },
                            evidence: current.evidence.clone(),
                        };
                        changed = true;
                    }
                }
                let mapped = SemanticExpressionMap::map_statement(&current, &|node| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && let Some(m) = safe.get(id)
                    {
                        return Arc::new(SemanticExpression {
                            kind: node.kind.clone(),
                            ty: m.clone(),
                            evidence: node.evidence.clone(),
                        });
                    }
                    node
                });
                if mapped != current {
                    changed = true;
                }
                statements.push(mapped);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    /// 位掩码多字段比较：`(v & M) == C` / `!= C`，M 恰好是若干互不重叠叶子字段掩码的并集且 `(C & ~M) == 0`。
    /// 拆成各被测字段的等值合取（==）或不等析取（!=）；若 v 含副作用且被测多于 1 个字段，先提升到新局部。
    fn try_masked_multi_field_equality(
        cmp: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        retyped_locals: &RefCell<HashMap<i32, TypeConstraint>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        hoisted_prefix: &mut Vec<SemanticStatement>,
        next_local: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &cmp.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (mask_expr, expected_const) = if let Some(value) = SemanticConstants::try_int64(right) {
            (Self::peel_integer_conversion(left), value)
        } else if let Some(value) = SemanticConstants::try_int64(left) {
            (Self::peel_integer_conversion(right), value)
        } else {
            return None;
        };

        let SemanticExpressionKind::Binary {
            operator: and_op,
            left: and_left,
            right: and_right,
        } = &mask_expr.kind
        else {
            return None;
        };
        if and_op.as_ref() != "&" {
            return None;
        }
        let (target_expr, mask_const) =
            if let Some(mask_value) = SemanticConstants::try_int64(and_right) {
                (and_left.clone(), mask_value)
            } else if let Some(mask_value) = SemanticConstants::try_int64(and_left) {
                (and_right.clone(), mask_value)
            } else {
                return None;
            };

        let mask_bits = mask_const as u64;
        let const_bits = expected_const as u64;
        if mask_bits == 0 || (const_bits & !mask_bits) != 0 {
            return None;
        }

        let whole = Self::whole_value_view(
            &Self::peel_integer_conversion(&target_expr),
            definitions,
            retyped_locals,
            lookup,
            context,
        )?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &whole.ty else {
            return None;
        };
        if is_primitive_value_type(owner)
            || lookup.is_value_type(owner, Some(context)) != Some(true)
        {
            return None;
        }
        let size = lookup.unboxed_instance_size(owner, Some(context))?;
        if size <= 0 || size > 8 {
            return None;
        }
        let fields = lookup.value_type_instance_fields(owner, Some(context))?;
        if fields.is_empty() || ValueImageDecoding::is_enum_layout(&fields) {
            return None;
        }

        // 最内层非重叠叶子字段（没有另一个更小的字段完全落在它之内）。
        let mut leaves: Vec<ValueTypeField> = fields
            .iter()
            .filter(|field| {
                let Some(w) = Self::field_bytes(&field.ty, lookup, context) else {
                    return false;
                };
                let _ = w;
                !fields.iter().any(|other| {
                    !std::ptr::eq(other, *field)
                        && Self::field_bytes(&other.ty, lookup, context).is_some_and(|ow| {
                            let w = Self::field_bytes(&field.ty, lookup, context).unwrap_or(0);
                            ow < w
                                && other.offset >= field.offset
                                && other.offset + ow <= field.offset + w
                        })
                })
            })
            .cloned()
            .collect();
        leaves.sort_by_key(|field| field.offset);

        let mut remaining_mask = mask_bits;
        let mut tested: Vec<(InstanceFieldBinding, u64)> = Vec::new();
        for field in &leaves {
            let Some(bytes) = Self::field_bytes(&field.ty, lookup, context) else {
                continue;
            };
            if !Self::is_integral_or_enum(&field.ty, lookup, context) {
                continue;
            }
            if field.offset + bytes > size {
                continue;
            }
            let shift = field.offset * 8;
            let full_mask: u64 = if bytes == 8 {
                u64::MAX
            } else {
                ((1u64 << (bytes * 8)) - 1) << shift
            };
            let bool_mask: u64 = if matches!(&field.ty, TypeConstraint::Integer { width: 1, .. }) {
                1u64 << shift
            } else {
                0
            };
            let overlap = remaining_mask & full_mask;
            if overlap == 0 {
                continue;
            }
            if overlap != full_mask && overlap != bool_mask {
                return None;
            }
            let field_val = (const_bits & overlap) >> shift;
            if matches!(&field.ty, TypeConstraint::Integer { width: 1, .. }) && field_val > 1 {
                return None;
            }
            tested.push((
                InstanceFieldBinding {
                    key: field.key.clone(),
                    ty: field.ty.clone(),
                },
                field_val,
            ));
            remaining_mask &= !overlap;
        }
        if remaining_mask != 0 || tested.is_empty() {
            return None;
        }

        let mut receiver = whole.clone();
        if tested.len() > 1
            && !matches!(
                &whole.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
            )
        {
            let tmp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_local,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: whole.ty.clone(),
                evidence: cmp.evidence.clone(),
            });
            *next_local += 1;
            hoisted_prefix.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: tmp.clone(),
                    value: whole.clone(),
                },
                evidence: cmp.evidence.clone(),
            });
            receiver = tmp;
        }

        let bool_type = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: cmp.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let is_eq = operator.as_ref() == "==";
        let mut combined: Option<Arc<SemanticExpression>> = None;
        for (field, raw) in &tested {
            let access = Self::access_field(&receiver, owner, field, &cmp.evidence);
            let clause = if matches!(&field.ty, TypeConstraint::Integer { width: 1, .. }) {
                let want_true = if is_eq { *raw != 0 } else { *raw == 0 };
                if want_true {
                    access
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("!"),
                            operand: access,
                        },
                        ty: bool_type.clone(),
                        evidence: cmp.evidence.clone(),
                    })
                }
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(if is_eq { "==" } else { "!=" }),
                        left: access,
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(*raw as i64),
                                written_to_register: false,
                            },
                            ty: field.ty.clone(),
                            evidence: cmp.evidence.clone(),
                        }),
                    },
                    ty: bool_type.clone(),
                    evidence: cmp.evidence.clone(),
                })
            };
            combined = Some(match combined {
                None => clause,
                Some(prev) => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(if is_eq { "&&" } else { "||" }),
                        left: prev,
                        right: clause,
                    },
                    ty: bool_type.clone(),
                    evidence: cmp.evidence.clone(),
                }),
            });
        }
        combined
    }

    /// 截断到 1/2/4 字节整数：从寄存器值按小端字节偏移落到最内层叶子字段。
    fn try_truncated_slice<F>(
        raw_operand: &Arc<SemanticExpression>,
        narrow: &TypeConstraint,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        retyped_locals: &RefCell<HashMap<i32, TypeConstraint>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        wrap_with: &F,
    ) -> Option<Arc<SemanticExpression>>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let narrow_width = match narrow {
            TypeConstraint::Integer { width, .. } => *width,
            _ => return None,
        };
        let narrow_signedness = match narrow {
            TypeConstraint::Integer { signedness, .. } => *signedness,
            _ => unreachable!(),
        };

        let mut operand = Self::peel_integer_conversion(raw_operand);
        if let SemanticExpressionKind::Local { id, .. } = &operand.kind
            && let Some(defined) = definitions.get(id)
            && (matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), ">>u" | ">>"))
                || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == super::register_lanes::LOAD))
        {
            operand = Self::peel_integer_conversion(defined);
        }

        let (raw_base, shift_bytes) = Self::truncated_from(&operand);
        let mut peeled_base = Self::peel_integer_conversion(&raw_base);
        if let SemanticExpressionKind::Local { id, .. } = &peeled_base.kind
            && let Some(base_def) = definitions.get(id)
            && RegisterLanes::try_load_lane(&Self::peel_integer_conversion(base_def)).is_some()
        {
            peeled_base = Self::peel_integer_conversion(base_def);
        }

        let mut lane_base_bytes: i64 = 0;
        let candidate_base = if let Some((lane_aggregate, lane_index)) =
            RegisterLanes::try_load_lane(&peeled_base)
            && matches!(lane_index, 0 | 1)
        {
            lane_base_bytes = lane_index as i64 * LANE_BYTES as i64;
            lane_aggregate
        } else {
            peeled_base.clone()
        };

        let whole = Self::whole_value_view(
            &candidate_base,
            definitions,
            retyped_locals,
            lookup,
            context,
        )?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &whole.ty else {
            return None;
        };
        if lookup.is_value_type(owner, Some(context)) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(owner, Some(context))?;
        if size <= 0 || size > 16 {
            return None;
        }
        if lookup
            .value_type_instance_fields(owner, Some(context))
            .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields))
        {
            return None;
        }

        let byte_offset = lane_base_bytes + shift_bytes;
        let access_bytes = narrow_width / 8;
        if byte_offset + access_bytes as i64 > size as i64 {
            return None;
        }

        // 先尝试按字节起点精确匹配叶子字段。
        if let Some(exact) = Self::field_at(owner, byte_offset, access_bytes, lookup, context)
            && Self::field_bytes(&exact.ty, lookup, context) == Some(access_bytes)
        {
            if let TypeConstraint::Integer {
                width: exact_bits,
                signedness: exact_sign,
                ..
            } = &exact.ty
                && *exact_bits == narrow_width
                && *exact_sign == narrow_signedness
            {
                return Some(Self::access_field(&whole, owner, &exact, evidence));
            }
            if Self::is_integral_or_enum(&exact.ty, lookup, context) {
                return Some(wrap_with(Self::access_field(
                    &whole, owner, &exact, evidence,
                )));
            }
        }

        // 起点落在更宽的整数字段内部：拆成 `(T)(v.field >> 8*delta)`。
        let (covering, inner_offset) =
            Self::innermost_leaf_covering(owner, byte_offset, access_bytes, lookup, context)?;
        if !Self::is_integral_or_enum(&covering.ty, lookup, context) {
            return None;
        }
        let field_expr = Self::access_field(&whole, owner, &covering, evidence);
        if inner_offset == 0 {
            return Some(wrap_with(field_expr));
        }

        let shift_type = if matches!(&covering.ty, TypeConstraint::Integer { width: 64, .. }) {
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        } else {
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let unsigned_field = if matches!(
            &covering.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) {
            field_expr.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: field_expr.clone(),
                },
                ty: shift_type.clone(),
                evidence: evidence.clone(),
            })
        };
        let shifted = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(">>u"),
                left: unsigned_field,
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(inner_offset * 8),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                }),
            },
            ty: shift_type,
            evidence: evidence.clone(),
        });
        Some(wrap_with(shifted))
    }

    /// 在值类型的最内层非重叠叶子字段里找出唯一完整覆盖 `[offset, offset + bytes)` 的字段。
    fn innermost_leaf_covering(
        owner: &TypeKey,
        offset: i64,
        bytes: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(InstanceFieldBinding, i64)> {
        let fields = lookup.value_type_instance_fields(owner, Some(context))?;
        if fields.is_empty() {
            return None;
        }
        let leaves: Vec<ValueTypeField> = fields
            .iter()
            .filter(|field| {
                let Some(width) = Self::field_bytes(&field.ty, lookup, context) else {
                    return false;
                };
                !fields.iter().any(|other| {
                    std::ptr::eq(other, *field) == false
                        && Self::field_bytes(&other.ty, lookup, context).is_some_and(|ow| {
                            ow < width
                                && other.offset >= field.offset
                                && other.offset + ow <= field.offset + width
                        })
                })
            })
            .cloned()
            .collect();
        let matches: Vec<&ValueTypeField> = leaves
            .iter()
            .filter(|field| {
                Self::field_bytes(&field.ty, lookup, context).is_some_and(|width| {
                    field.offset as i64 <= offset
                        && offset + bytes as i64 <= field.offset as i64 + width as i64
                })
            })
            .collect();
        match matches.as_slice() {
            [only] => Some((
                InstanceFieldBinding {
                    key: only.key.clone(),
                    ty: only.ty.clone(),
                },
                offset - only.offset as i64,
            )),
            _ => None,
        }
    }

    fn is_integral_or_enum(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if lookup
                    .value_type_instance_fields(key, Some(context))
                    .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields)))
    }

    /// Nullable<T> 的私有字段改为公开方法调用（GetValueOrDefault() / get_HasValue()）。
    fn access_field(
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        field: &InstanceFieldBinding,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Nullable`1" {
            let method_name = match field.key.name.as_ref() {
                "value" => Some("GetValueOrDefault"),
                "hasValue" => Some("get_HasValue"),
                _ => None,
            };
            if let Some(method_name) = method_name {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: Some(MethodKey::new(owner.clone(), method_name)),
                        display_name: Arc::from(method_name),
                        receiver: Some(receiver.clone()),
                        arguments: Arc::from(Vec::<SemanticExpression>::new()),
                        dispatch: CallDispatch::Direct,
                        parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                        structure_return: None,
                        inlined_accessor: InlinedAccessorKind::Getter,
                        inlined_field: Some(field.key.clone()),
                        hidden_method_info: None,
                        runtime_method_stack_offset: None,
                        generic_arguments_proven: false,
                        instance_value_return: None,
                        usage_instance: None,
                        receiver_read: None,
                        limited_argument: None,
                        is_fully_shared_callee: false,
                        shared_generic_pointer_param_mask: 0,
                    },
                    ty: field.ty.clone(),
                    evidence: evidence.clone(),
                });
            }
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// `((v >> 8j) & m1) & m2 …`：所有掩码合起来正好是偏移 j 处那个字段的宽度时，就是那个字段。
    fn masked_field(
        and_expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        retyped_locals: &RefCell<HashMap<i32, TypeConstraint>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut mask: i64 = -1;
        let mut current = and_expression.clone();
        for _depth in 0..8 {
            // 中间那一级掩码常落在局部上：沿单赋值局部接着看。
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = definitions.get(id)
                && matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "&" | ">>u" | ">>"))
            {
                current = defined.clone();
                continue;
            }
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
            else {
                break;
            };
            if operator.as_ref() != "&" {
                break;
            }
            let operand = if let Some(bits) = SemanticConstants::try_int64(right) {
                mask &= bits;
                left.clone()
            } else if let Some(bits) = SemanticConstants::try_int64(left) {
                mask &= bits;
                right.clone()
            } else {
                break;
            };
            current = Self::peel_integer_conversion(&operand);
        }

        let mut offset: i64 = 0;
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
            && let Some(shifted) = SemanticConstants::try_int64(right)
            && shifted > 0
            && shifted % 8 == 0
            && shifted < 64
        {
            offset = shifted / 8;
            current = left.clone();
        }

        let whole = Self::whole_value_view(
            &Self::peel_integer_conversion(&current),
            definitions,
            retyped_locals,
            lookup,
            context,
        )?;
        let mask_bytes = if mask > 0 && (mask & (mask + 1)) == 0 {
            (mask as u64).count_ones() as i32 / 8
        } else {
            0
        };
        if Arc::ptr_eq(&whole, and_expression) || mask_bytes <= 0 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &whole.ty else {
            return None;
        };
        if lookup.is_value_type(owner, Some(context)) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(owner, Some(context))?;
        if size > 8 {
            return None;
        }
        let field = Self::field_at(owner, offset, mask_bytes, lookup, context)?;
        let width = Self::field_bytes(&field.ty, lookup, context)?;
        if offset + width as i64 > size as i64 {
            return None;
        }
        if mask != (1i64 << (8 * width)) - 1 {
            return None;
        }
        Some(Self::access_field(
            &whole,
            owner,
            &field,
            &and_expression.evidence,
        ))
    }

    /// 截断的操作数：`x >> 8k` 是从第 k 个字节起，别的从第 0 个字节起。
    fn truncated_from(operand: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, i64) {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &operand.kind
            && matches!(operator.as_ref(), ">>u" | ">>")
            && let Some(bits) = SemanticConstants::try_int64(right)
            && bits > 0
            && bits % 8 == 0
            && bits < 64
        {
            return (left.clone(), bits / 8);
        }
        (operand.clone(), 0)
    }

    /// 1) 盖住整颗值类型的那个联合成员的读，按位就是那颗值本身；
    /// 2) 仅赋一次、被局部定型退化成 i64/Unknown 但定义式仍是 ≤8 字节值类型的局部，按其真实值类型视之并登记。
    fn whole_value_view(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        retyped_locals: &RefCell<HashMap<i32, TypeConstraint>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Field {
            key: member,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && let TypeConstraint::ManagedValue { ty: holder, .. } = &receiver.ty
            && let Some(size) = lookup.unboxed_instance_size(holder, Some(context))
            && let Some(fields) = lookup.value_type_instance_fields(holder, Some(context))
            && let Some(matched) = fields.iter().find(|field| field.key == *member)
            && matched.offset == 0
            && Self::field_bytes(&matched.ty, lookup, context) == Some(size)
            && fields.iter().filter(|field| field.offset < size).count() > 1
        {
            return Some(receiver.clone());
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && matches!(
                &expression.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            )
            && let Some(defined) = definitions.get(id)
        {
            let peeled = Self::peel_integer_conversion(defined);
            if let TypeConstraint::ManagedValue { ty: def_owner, .. } = &peeled.ty
                && !is_primitive_value_type(def_owner)
                && lookup.is_value_type(def_owner, Some(context)) == Some(true)
                && lookup
                    .unboxed_instance_size(def_owner, Some(context))
                    .is_some_and(|size| size > 0 && size <= 8)
                && !lookup
                    .value_type_instance_fields(def_owner, Some(context))
                    .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields))
            {
                retyped_locals
                    .borrow_mut()
                    .entry(*id)
                    .or_insert_with(|| peeled.ty.clone());
                return Some(Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: peeled.ty.clone(),
                    evidence: expression.evidence.clone(),
                }));
            }
        }
        Some(expression.clone())
    }

    /// 偏移 `offset` 处、宽 `bytes` 字节的那个字段。联合按宽度挑；布局列不出时退回按偏移查。
    fn field_at(
        owner: &TypeKey,
        offset: i64,
        bytes: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if let Some(fields) = lookup.value_type_instance_fields(owner, Some(context)) {
            let exact: Vec<&ValueTypeField> = fields
                .iter()
                .filter(|field| {
                    field.offset as i64 == offset
                        && Self::field_bytes(&field.ty, lookup, context) == Some(bytes)
                })
                .collect();
            if exact.len() == 1 {
                return Some(InstanceFieldBinding {
                    key: exact[0].key.clone(),
                    ty: exact[0].ty.clone(),
                });
            }
            if fields
                .iter()
                .filter(|field| field.offset as i64 == offset)
                .count()
                > 1
            {
                return None;
            }
        }
        lookup.find_instance_field(owner, offset, Some(context))
    }

    /// 只能是 0 或 1 的值：比较、bool、常数 0 / 1，或只赋值一次、定义是这些的局部。
    fn is_zero_or_one(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u" | "eq" | "ne"
            ),
            _ if matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. }) => true,
            SemanticExpressionKind::Constant { .. } => {
                SemanticConstants::try_int64(expression).is_some_and(|value| matches!(value, 0 | 1))
            }
            SemanticExpressionKind::Local { id, .. } if depth < 4 => definitions
                .get(id)
                .is_some_and(|defined| Self::is_zero_or_one(defined, definitions, depth + 1)),
            _ => false,
        }
    }

    fn peel_integer_conversion(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && (matches!(&expression.ty, TypeConstraint::Integer { .. })
                || operator.as_ref() == "to_pointer")
        {
            return Self::peel_integer_conversion(operand);
        }
        expression.clone()
    }

    fn preserve_shift_signedness(
        field_expr: &Arc<SemanticExpression>,
        shift_operator: &str,
        field_type: &TypeConstraint,
        shift_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if let TypeConstraint::Integer {
            width: field_width,
            signedness: field_sign,
            ..
        } = field_type
            && *field_width < 64
        {
            // 算术右移作用在无符号窄字段上时，硬件执行符号扩展：需保留有符号视图转换。
            if shift_operator == ">>" && *field_sign == Signedness::Unsigned {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: field_expr.clone(),
                    },
                    ty: TypeConstraint::Integer {
                        width: *field_width,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                });
            }
            // 逻辑右移作用在有符号窄字段上且外层结果明确为更宽的无符号整数时，需先转为同宽无符号整数。
            if shift_operator == ">>u"
                && *field_sign == Signedness::Signed
                && matches!(shift_type, TypeConstraint::Integer { width: shift_width, signedness: Signedness::Unsigned, .. } if *shift_width > *field_width)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: field_expr.clone(),
                    },
                    ty: TypeConstraint::Integer {
                        width: *field_width,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                });
            }
        }
        field_expr.clone()
    }

    fn field_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                    Some(width / 8)
                }
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let fields = lookup.value_type_instance_fields(key, Some(context))?;
                if ValueImageDecoding::is_enum_layout(&fields)
                    && let Some(size) = lookup.unboxed_instance_size(key, Some(context))
                    && matches!(size, 1 | 2 | 4 | 8)
                {
                    Some(size)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn managed_owner(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }
}
