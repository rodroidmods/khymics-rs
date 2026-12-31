//! Port of `Khymics.Decompiler/Structuring/StructuredWidthCompareFoldingPass.cs` (245 lines):
//! 按寄存器位宽做的比较，换回源码按值类型写的比较。都是精确的等价变换，不看名字：
//! - 测符号位：`(x & 2^(w-1)) == 0`（`tbz w0, #31`），x 是有符号的 w 位整数，就是 `x >= 0`；`!= 0` 是 `x < 0`
//!   （g3 ChainOffer：`(ulong)((ulong)(int)offerID & 2147483648UL) == 0`）。
//! - 两边都是 32 位值的零扩展（`v & 0xFFFFFFFF`、`(ulong)(uint)v`）：零扩展是单射，`zext(a) == zext(b)` 就是 `a == b`
//!   （g3 RFShatterAdvanced：`(ulong)k != (ulong)((ulong)list[0] & 4294967295UL)`）。
//! - 数组下标里的零扩展（`uxtw` 寻址）：越界检查已经证明下标落在 [0, Length)，`a[i & 0xFFFFFFFF]` 就是 `a[i]`。
//! - 打包移位比较：有符号 32 位的 x 左移 32 位是 `x · 2^32`（不溢出），`((long)x << 32) >= K` 就是 `x >= ⌈K / 2^32⌉`
//!   （g3 SurfaceGenerator：`4294967297L <= (long)points2D.Length << 32` 是 `points2D.Length >= 2`）。移位的结果先进了一个只写一次的局部、
//!   移位的操作数在方法里又不会变时，比较穿过那个局部。
//!
//! NOTE(port): C# `ScalarizedValueMerge.Writes(body, id)`（被写次数普查，
//! `ScalarizedValueMerge.cs` 尚未移植）在此按原式逐字镜像为本地
//! `scalarized_writes`（语义语句计一笔、头表达式按引用传出与 foreach/using/catch
//! 绑定记 `Invalid = 1 << 20`）；该趟落地后换回其 `Writes`。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::scalarized_value_merge::ScalarizedValueMerge;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const WORD: i64 = 1 << 32;

/// C# `StructuredWidthCompareFoldingPass : IStructuredResugaringPass`。
pub struct StructuredWidthCompareFoldingPass;

impl Default for StructuredWidthCompareFoldingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredWidthCompareFoldingPass {
    pub fn new() -> Self {
        Self
    }

    fn compare(
        compare: &Arc<SemanticExpression>,
        shifted: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (operator, left, right) = match &compare.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), left.clone(), right.clone()),
            _ => return None,
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
            return None;
        }

        // 测符号位。
        if matches!(operator.as_ref(), "==" | "!=") {
            let masked_candidate: Option<Arc<SemanticExpression>> = if Self::is_zero(&right) {
                Some(left.clone())
            } else if Self::is_zero(&left) {
                Some(right.clone())
            } else {
                None
            };
            if let Some(masked) = masked_candidate
                && matches!(&masked.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
                && let Some(tested) = Self::sign_tested(&masked)
            {
                return Some(Self::binary(
                    if operator.as_ref() == "==" { ">=" } else { "<" },
                    tested.clone(),
                    Arc::new(SemanticExpression::constant(
                        ConstValue::I64(0),
                        tested.ty.clone(),
                        compare.evidence.clone(),
                    )),
                    compare.ty.clone(),
                    compare.evidence.clone(),
                ));
            }
        }

        // 两边都是 32 位值的零扩展（要求同符号性：C# 中 `int == uint` 会符号扩展 `int` 到 `long`，-1 与 uint.MaxValue 会变 false）。
        if matches!(operator.as_ref(), "==" | "!=")
            && let Some(left_extended) = Self::zero_extended(&left)
            && let Some(right_extended) = Self::zero_extended(&right)
            && Self::same_signedness(&left_extended.ty, &right_extended.ty)
        {
            return Some(Self::binary(
                operator.as_ref(),
                left_extended,
                right_extended,
                compare.ty.clone(),
                compare.evidence.clone(),
            ));
        }

        // 打包移位比较：仅限有符号 64 位比较，常量在哪边都行，换到右边再算。
        if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
            && (matches!(
                &left.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) || matches!(
                &right.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            ))
        {
            return None;
        }

        let (value, constant, op) = if let Some(k) = SemanticConstants::try_int64(&right)
            && SemanticConstants::try_int64(&left).is_none()
        {
            (Some(left.clone()), k, operator.clone())
        } else if let Some(k) = SemanticConstants::try_int64(&left)
            && SemanticConstants::try_int64(&right).is_none()
        {
            (Some(right.clone()), k, Arc::from(Self::mirrored(&operator)))
        } else {
            (None, 0, operator.clone())
        };
        let value = value?;
        let x = Self::shifted(&value, shifted)?;

        let (bound, replaced): (i64, Arc<str>) = match op.as_ref() {
            ">=" => (Self::ceiling(constant), Arc::from(">=")),
            "<" => (Self::ceiling(constant), Arc::from("<")),
            ">" => (Self::floor(constant), Arc::from(">")),
            "<=" => (Self::floor(constant), Arc::from("<=")),
            _ => {
                if constant % WORD == 0 {
                    (constant / WORD, op.clone())
                } else {
                    (i64::MIN, op.clone())
                }
            }
        };
        if bound == i64::MIN || bound < i64::from(i32::MIN) || bound > i64::from(i32::MAX) {
            return None;
        }

        Some(Self::binary(
            replaced.as_ref(),
            x,
            Arc::new(SemanticExpression::constant(
                ConstValue::I32(bound as i32),
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: compare.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                compare.evidence.clone(),
            )),
            compare.ty.clone(),
            compare.evidence.clone(),
        ))
    }

    fn same_signedness(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        Self::is_unsigned(left) == Self::is_unsigned(right)
    }

    fn is_unsigned(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        ) || matches!(
            ty,
            TypeConstraint::Enum { underlying, .. }
                if matches!(underlying.as_ref(), TypeConstraint::Integer { signedness: Signedness::Unsigned, .. })
        )
    }

    fn floor(constant: i64) -> i64 {
        let value = i128::from(constant);
        let word = i128::from(WORD);
        (if value >= 0 {
            value / word
        } else {
            -((-value + word - 1) / word)
        }) as i64
    }

    fn ceiling(constant: i64) -> i64 {
        let value = i128::from(constant);
        let word = i128::from(WORD);
        (if value <= 0 {
            value / word
        } else {
            (value + word - 1) / word
        }) as i64
    }

    fn mirrored(op: &str) -> &str {
        match op {
            "<" => ">",
            "<=" => ">=",
            ">" => "<",
            ">=" => "<=",
            _ => op,
        }
    }

    /// `x & 2^(w-1)`，x 去掉加宽转换之后是有符号的 w 位整数：返回 x。
    fn sign_tested(masked: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let (masked_left, masked_right) = match &masked.kind {
            SemanticExpressionKind::Binary { left, right, .. } => (left.clone(), right.clone()),
            _ => return None,
        };
        let (operand, mask) = if let Some(value) = SemanticConstants::try_int64(&masked_right) {
            (Some(masked_left), value)
        } else if let Some(value) = SemanticConstants::try_int64(&masked_left) {
            (Some(masked_right), value)
        } else {
            (None, 0)
        };
        let operand = operand?;
        let inner = Self::unwidened(&operand)?;
        let width = Self::signed_width(&inner.ty)?;

        if (width < 64 && (mask as u64) == (1u64 << (width - 1) as u32))
            || (width == 64 && mask == i64::MIN)
        {
            Some(inner)
        } else {
            None
        }
    }

    /// 一个 32 位值的零扩展（`v & 0xFFFFFFFF`、`zero_extend(v)`、`(ulong)(uint)v`）：返回 v。
    fn zero_extended(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                let (operand, mask) = if let Some(mask) = SemanticConstants::try_int64(right) {
                    (Some(left.clone()), mask)
                } else if let Some(mask) = SemanticConstants::try_int64(left) {
                    (Some(right.clone()), mask)
                } else {
                    (None, 0)
                };
                let operand = operand?;
                if mask != 0xFFFF_FFFF {
                    return None;
                }
                let inner = Self::unwidened(&operand)?;
                if Self::width(&inner.ty) == Some(32) {
                    Some(inner)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "zero_extend" | "uint_convert" | "cast")
                    && matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) =>
            {
                let inner = Self::unwidened(operand)?;
                if matches!(
                    &inner.ty,
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Unsigned,
                        ..
                    }
                ) {
                    Some(inner)
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "cast"
                    && matches!(
                        &expression.ty,
                        TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unsigned,
                            ..
                        }
                    ) =>
            {
                Self::zero_extended(operand)
            }
            _ => None,
        }
    }

    /// 值是有符号 32 位 x 左移 32 位（直接的移位，或只写一次、装着它的局部）：返回 x。
    fn shifted(
        value: &Arc<SemanticExpression>,
        shifted: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some(x) = shifted.get(id)
        {
            return Some(x.clone());
        }
        Self::shift_operand(value)
    }

    fn shift_operand(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let (operator, operand, amount) = match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), left.clone(), right.clone()),
            _ => return None,
        };
        if operator.as_ref() != "<<"
            || !matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
        {
            return None;
        }
        let bits = SemanticConstants::try_int64(&amount)?;
        if bits != 32 {
            return None;
        }
        let inner = Self::unwidened(&operand)?;
        if Self::signed_width(&inner.ty) == Some(32) {
            Some(inner)
        } else {
            None
        }
    }

    /// 只写一次、值是 `(long)x << 32` 的局部；x 里提到的局部在方法里也只写一次、形参没被写过（比较时读 x 还是那个值）。
    fn shifted_locals(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        let mut result: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in StructuredExpressionWalk::semantics(body) {
            let (local_id, value) = match &statement.kind {
                SemanticStatementKind::Assign { target, value } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => (*id, value.clone()),
                    _ => continue,
                },
                _ => continue,
            };
            let Some(x) = Self::shift_operand(&value) else {
                continue;
            };
            if scalarized_writes(body, local_id) != 1 {
                continue;
            }
            let all_pure = SemanticExpressionWalk::all(Some(&x)).iter().all(|node| match &node.kind {
                SemanticExpressionKind::Local { id: inner_id, .. } => {
                    scalarized_writes(body, *inner_id) == 1
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    let index = *index;
                    !StructuredLocalWrites::writes_same(
                        body,
                        &|candidate: &SemanticExpression| {
                            matches!(&candidate.kind, SemanticExpressionKind::Parameter { index: candidate_index, .. } if *candidate_index == index)
                        },
                    )
                }
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. } => false,
                SemanticExpressionKind::Field { key, .. } => {
                    matches!(key.name.as_ref(), "Length" | "length")
                }
                _ => true,
            });
            if all_pure {
                result.insert(local_id, x);
            }
        }

        result
    }

    /// 去掉加宽的转换（结果不比操作数窄）。
    fn unwidened(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        loop {
            let next = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "int_convert" | "uint_convert" | "zero_extend" | "sign_extend"
                    ) =>
                {
                    let outer = Self::width(&current.ty)?;
                    let inner = Self::width(&operand.ty)?;
                    if outer >= inner {
                        operand.clone()
                    } else {
                        return if Self::width(&current.ty).is_some() {
                            Some(current)
                        } else {
                            None
                        };
                    }
                }
                _ => {
                    return if Self::width(&current.ty).is_some() {
                        Some(current)
                    } else {
                        None
                    };
                }
            };
            current = next;
        }
    }

    fn width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 1 => Some(*width),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(*width),
                _ => None,
            },
            _ => None,
        }
    }

    fn signed_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                ..
            } if *width > 1 => Some(*width),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Signed,
                    ..
                } => Some(*width),
                _ => None,
            },
            _ => None,
        }
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    fn binary(
        operator: &str,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(operator),
                left,
                right,
            },
            ty,
            evidence,
        })
    }
}

impl IStructuredResugaringPass for StructuredWidthCompareFoldingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let shifted = Self::shifted_locals(&body);
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        Box::new(StructuredExpressionMap::map(
            &body,
            &|node: Arc<SemanticExpression>| match &node.kind {
                SemanticExpressionKind::Binary { .. } => {
                    Self::compare(&node, &shifted).unwrap_or(node)
                }
                // 两个下标都是按 32 位用的（T[,] 的访问器收的是 int）。
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } => {
                    let peeled_index = Self::zero_extended(index);
                    let peeled_second = second
                        .as_ref()
                        .and_then(|trailing| Self::zero_extended(trailing));
                    if peeled_index.is_none() && peeled_second.is_none() {
                        return node;
                    }
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: array.clone(),
                            index: peeled_index.unwrap_or_else(|| index.clone()),
                            second: peeled_second.or_else(|| second.clone()),
                            extra_indices: extra_indices.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
                _ => node,
            },
            none,
        ))
    }
}

/// C# `ScalarizedValueMerge.Writes` 的镜像（见文件头 NOTE(port)）。
fn scalarized_writes(statement: &StructuredStatement, id: i32) -> i32 {
    ScalarizedValueMerge::writes(statement, id)
}
