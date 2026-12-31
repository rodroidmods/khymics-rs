//! Port of `Khymics.Decompiler/Structuring/StructuredConstantOffsetFoldPass.cs` (104 lines):
//! 整数上叠在一起的常数偏移合成一个：`i - 1 + 1` 是 `i`，`num29 - 2 + 3` 是 `num29 + 1`。
//! 偏置计数改基（`InductionRebasePass`）、单次使用内联都会把 `t = i - 1` 代进 `t + 1`，代完不再化简
//! （UIButton 的 `hitTestCorners[i - 1 + 1]`、CameraBloom 的 `num4 - 3 - 1 + 1 + 1`，全量约三十处）。
//!
//! 模 2^n 下 `(x ± a) ± b` 恒等于 `x ± (a ± b)`，前提是两次运算同宽：内外两层都是同一位宽的整数（加减与符号无关，
//! 符号定没定都一样；合出来的节点取外层的类型）或都还没定型（Conflict / 未知，寄存器运算本来同宽）才合。带 f 的浮点运算、类型是浮点 / 托管引用的不动；合出来的偏移
//! 超出 int 范围的不动。判据只看运算符、常数与类型。

use std::sync::Arc;

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredConstantOffsetFoldPass : IStructuredResugaringPass`。
pub struct StructuredConstantOffsetFoldPass;

impl IStructuredResugaringPass for StructuredConstantOffsetFoldPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| Self::fold(node).is_some())
        {
            let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
            Box::new(StructuredExpressionMap::map(
                &body,
                &|node: Arc<SemanticExpression>| Self::fold(&node).unwrap_or(node),
                none,
            ))
        } else {
            body
        }
    }
}

/// `Offset` 的结果：运算本身、根、那个常数与带符号的偏移。
struct OffsetInfo {
    outer: Arc<SemanticExpression>,
    root: Arc<SemanticExpression>,
    constant: Arc<SemanticExpression>,
    offset: i64,
}

impl StructuredConstantOffsetFoldPass {
    /// C# `Fold`：两层偏移合成一层；不是两层同宽的整数常数偏移时给 null。自底向上走，更长的链由里往外一层层合。
    pub fn fold(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let outer = Self::offset(expression)?;
        let nested = Self::offset(&outer.root)?;
        if !Self::same_width(&outer.outer.ty, &nested.outer.ty) {
            return None;
        }

        let sum = nested.offset as i128 + outer.offset as i128;
        // 排除 int.MinValue：Abs(int.MinValue) == 2147483648 强转回 int 会回绕为 -2147483648，导致 `- 2147483648` 翻号！
        if sum <= i32::MIN as i128 || sum > i32::MAX as i128 {
            return None;
        }

        let magnitude = sum.abs() as i64;
        if sum == 0 {
            return Some(nested.root.clone());
        }

        let SemanticExpressionKind::Constant { value, .. } = &outer.constant.kind else {
            return None;
        };
        // 装箱的整数种类照外层那个常数（立即数从哪种寄存器来的痕迹），值换成合出来的偏移。
        let new_value = match value {
            ConstValue::I32(_) => ConstValue::I32(magnitude as i32),
            ConstValue::U32(_) => ConstValue::U32(magnitude as u32),
            ConstValue::U64(_) => ConstValue::U64(magnitude as u64),
            _ => ConstValue::I64(magnitude),
        };
        let mut constant = (*outer.constant).clone();
        if let SemanticExpressionKind::Constant {
            value: ref mut slot,
            ..
        } = constant.kind
        {
            *slot = new_value;
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if sum > 0 { "+" } else { "-" }),
                left: nested.root.clone(),
                right: Arc::new(constant),
            },
            ty: outer.outer.ty.clone(),
            evidence: outer.outer.evidence.clone(),
        }))
    }

    /// C# `Offset`：`x + c` / `c + x` / `x - c`（c 是整数常数）：给出运算本身、x、那个常数与带符号的偏移。
    fn offset(expression: &Arc<SemanticExpression>) -> Option<OffsetInfo> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") || !Self::is_integer_operation(&expression.ty) {
            return None;
        }

        if operator.as_ref() == "+" {
            if Self::is_integer(right) {
                let value = SemanticConstants::try_int64(right).expect("checked by is_integer");
                return Some(OffsetInfo {
                    outer: expression.clone(),
                    root: left.clone(),
                    constant: right.clone(),
                    offset: value,
                });
            }
            if Self::is_integer(left) {
                let value = SemanticConstants::try_int64(left).expect("checked by is_integer");
                return Some(OffsetInfo {
                    outer: expression.clone(),
                    root: right.clone(),
                    constant: left.clone(),
                    offset: value,
                });
            }
            return None;
        }

        // "-"
        if Self::is_integer(right) {
            let value = SemanticConstants::try_int64(right).expect("checked by is_integer");
            if value != i64::MIN {
                return Some(OffsetInfo {
                    outer: expression.clone(),
                    root: left.clone(),
                    constant: right.clone(),
                    offset: -value,
                });
            }
        }
        None
    }

    /// C# `IsInteger`。
    fn is_integer(constant: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return false;
        };
        !matches!(
            value,
            ConstValue::Null
                | ConstValue::Bool(_)
                | ConstValue::Char(_)
                | ConstValue::F32(_)
                | ConstValue::F64(_)
                | ConstValue::Str(_)
                | ConstValue::Type(_)
                | ConstValue::Undef
        ) && !matches!(constant.ty, khymics_core::ir::TypeConstraint::Float { .. })
            && SemanticConstants::try_int64(constant).is_some()
    }

    /// C# `IsIntegerOperation`：运算是整数运算：节点类型是整数，或还没定型（不带 f 的 +/- 本来就是整数 / 地址运算）。
    fn is_integer_operation(ty: &khymics_core::ir::TypeConstraint) -> bool {
        matches!(
            ty,
            khymics_core::ir::TypeConstraint::Integer { width, .. } if *width > 1
        ) || matches!(
            ty,
            khymics_core::ir::TypeConstraint::Conflict { .. }
                | khymics_core::ir::TypeConstraint::Unknown { .. }
        )
    }

    /// C# `SameWidth`。
    fn same_width(
        outer: &khymics_core::ir::TypeConstraint,
        inner: &khymics_core::ir::TypeConstraint,
    ) -> bool {
        match (outer, inner) {
            (
                khymics_core::ir::TypeConstraint::Integer { width: left, .. },
                khymics_core::ir::TypeConstraint::Integer { width: right, .. },
            ) => left == right,
            (
                khymics_core::ir::TypeConstraint::Conflict { .. }
                | khymics_core::ir::TypeConstraint::Unknown { .. },
                khymics_core::ir::TypeConstraint::Conflict { .. }
                | khymics_core::ir::TypeConstraint::Unknown { .. },
            ) => true,
            _ => false,
        }
    }
}
