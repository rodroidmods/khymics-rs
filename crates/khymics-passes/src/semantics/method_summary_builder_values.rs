//! Port of `MethodSummaryBuilder.Values.cs`：`SummaryBuildSession` 的附加 impl。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind};

use super::method_summary::{SummaryCanonical, SummaryValue, SummaryValueKind};
use super::method_summary_builder::SummaryBuildSession;

impl SummaryBuildSession<'_> {
    pub(crate) fn describe_computed(&mut self, expression: &SemanticExpression) -> SummaryValue {
        let Some(formula) = self.value_formula(expression) else {
            self.exact = false;
            return SummaryValue::new(SummaryValueKind::Unknown);
        };

        SummaryValue {
            kind: SummaryValueKind::Computed,
            parameter_index: None,
            location: None,
            ty: None,
            literal: Some(Arc::from(formula)),
        }
    }

    fn value_formula(&self, expression: &SemanticExpression) -> Option<String> {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("{{p:{index}}}")),
            SemanticExpressionKind::Constant { value, .. } => {
                Some(format!("constant:{}", Self::literal(value)))
            }
            SemanticExpressionKind::Local { id, .. } => {
                let origin = self.local_origins.get(id)?;
                Self::formula_for(origin)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => self.combine_formula(
                &format!("binary:{}", SummaryCanonical::literal_str(operator)),
                left,
                right,
            ),
            SemanticExpressionKind::Unary { operator, operand } => {
                let operand_formula = self.value_formula(operand)?;
                Some(format!(
                    "unary:{}({operand_formula})",
                    SummaryCanonical::literal_str(operator)
                ))
            }
            _ => None,
        }
    }

    fn combine_formula(
        &self,
        operation: &str,
        left_expression: &SemanticExpression,
        right_expression: &SemanticExpression,
    ) -> Option<String> {
        let left = self.value_formula(left_expression)?;
        let right = self.value_formula(right_expression)?;
        Some(format!("{operation}({left},{right})"))
    }

    fn formula_for(value: &SummaryValue) -> Option<String> {
        match value.kind {
            SummaryValueKind::Parameter => {
                value.parameter_index.map(|index| format!("{{p:{index}}}"))
            }
            SummaryValueKind::Constant => Some(format!(
                "constant:{}",
                value.literal.as_deref().unwrap_or("null")
            )),
            SummaryValueKind::Computed => value.literal.as_ref().map(|literal| literal.to_string()),
            _ => None,
        }
    }
}
