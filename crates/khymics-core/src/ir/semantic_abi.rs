//! Port of `Khymics.Decompiler/Ir/SemanticAbi.cs`.

use std::sync::Arc;

use super::semantic_ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};
use super::type_constraints::TypeConstraint;

/// Caller-saved registers clobbered by a call, and argument registers this
/// method never wrote. The emitter drops them as standalone statements; the
/// structurer also skips them when looking at "the next statement". The text is
/// this repository's lowering marker, independent of Unity / metadata version.
pub struct SemanticAbi;

impl SemanticAbi {
    pub fn is_placeholder(expression: &SemanticExpression) -> bool {
        Self::is_caller_saved(expression) || Self::is_unbound_live_in(expression)
    }

    pub fn is_caller_saved(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Unknown { reason, .. }
                if reason.starts_with("调用破坏了 caller-saved")
        )
    }

    pub fn is_unbound_live_in(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Unknown { reason, .. }
                if reason.starts_with("未绑定的 SSA live-in ")
        )
    }

    pub fn is_placeholder_statement(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Self::is_placeholder(value),
            SemanticStatementKind::Expression { value } => Self::is_placeholder(value),
            _ => false,
        }
    }

    pub fn is_caller_saved_statement(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Self::is_caller_saved(value),
            SemanticStatementKind::Expression { value } => Self::is_caller_saved(value),
            _ => false,
        }
    }

    /// Extra AAPCS64 integer-register residue: an unbound / caller-saved value
    /// first masked to full width (`and wN, wN, #0xffffffff`) or compared with
    /// 0, then pushed into the call tail. A bare placeholder is not residue — it
    /// could be a lost enum / object and must not be deleted as an extra arg.
    pub fn is_register_residue_with<F>(expression: &SemanticExpression, is_placeholder: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> bool,
    {
        let expression = Self::peel_integer_convert(Arc::new(expression.clone()));
        if let Some(tested) = Self::is_boolean_test(&expression) {
            return Self::is_register_residue_with(&tested, is_placeholder)
                || (is_placeholder(&Self::peel_integer_convert(tested.clone()))
                    && !matches!(&tested.ty, TypeConstraint::Enum { .. }));
        }

        match Self::try_width_mask_operand(&expression) {
            Some(masked) => is_placeholder(&Self::peel_integer_convert(masked)),
            None => false,
        }
    }

    pub fn peel_integer_convert(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut expression = expression;
        loop {
            let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
                break;
            };
            if !matches!(
                &**operator,
                "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
            ) {
                break;
            }

            expression = operand.clone();
        }

        expression
    }

    pub fn try_width_mask_operand(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };

        if &**operator != "&" {
            return None;
        }

        if Self::is_width_mask_constant(right) {
            return Some(left.clone());
        }

        if Self::is_width_mask_constant(left) {
            return Some(right.clone());
        }

        None
    }

    pub fn is_width_mask_constant(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => matches!(
                Self::try_u64(value),
                Some(0xFF) | Some(0xFFFF) | Some(0xFFFF_FFFF)
            ),
            _ => false,
        }
    }

    fn is_boolean_test(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
            if &**operator == "!" {
                return Some(operand.clone());
            }
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };

        if !matches!(&**operator, "==" | "!=" | "eq" | "ne") {
            return None;
        }

        if Self::is_integer_zero(right) {
            return Some(left.clone());
        }

        if Self::is_integer_zero(left) {
            return Some(right.clone());
        }

        None
    }

    fn is_integer_zero(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => Self::try_u64(value) == Some(0),
            _ => false,
        }
    }

    fn try_u64(value: &ConstValue) -> Option<u64> {
        match value {
            ConstValue::U64(v) => Some(*v),
            ConstValue::I64(v) if *v >= 0 => Some(*v as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::I32(v) if *v >= 0 => Some(*v as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::I16(v) if *v >= 0 => Some(*v as u64),
            ConstValue::U8(v) => Some(*v as u64),
            _ => None,
        }
    }
}
