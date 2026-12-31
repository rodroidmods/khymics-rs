//! Port of `MethodSummaryBuilder.Effects.cs`：`SummaryBuildSession` 的附加 impl。

use std::sync::Arc;

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::TypeKey;

use super::method_summary::{
    MethodEffectKind, OrderedMethodEffect, SummaryAllocationEffect, SummaryLocation,
    SummaryLocationKind, SummaryMemoryEffect, SummaryParameterUse, SummaryThrowEffect,
    SummaryValue, SummaryValueKind,
};
use super::method_summary_builder::SummaryBuildSession;

impl SummaryBuildSession<'_> {
    pub(crate) fn mark_parameters(
        &mut self,
        expression: &SemanticExpression,
        use_flag: SummaryParameterUse,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => {
                let index = *index;
                self.mark_parameter(index, use_flag);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let (left, right) = (left.clone(), right.clone());
                self.mark_parameters(&left, use_flag);
                self.mark_parameters(&right, use_flag);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let operand = operand.clone();
                self.mark_parameters(&operand, use_flag);
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let receiver = receiver.clone();
                self.mark_parameters(&receiver, use_flag);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let (array, index, second) = (array.clone(), index.clone(), second.clone());
                self.mark_parameters(&array, use_flag);
                self.mark_parameters(&index, use_flag);
                if let Some(trailing) = &second {
                    self.mark_parameters(trailing, use_flag);
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    let receiver = receiver.clone();
                    self.mark_parameters(&receiver, use_flag);
                }
                for argument in arguments.iter() {
                    self.mark_parameters(argument, use_flag);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    self.mark_parameters(argument, use_flag);
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                // C# `created.Operands`：各维长度 + 初始化器元素。
                let value = expression.clone();
                for operand in value.operands() {
                    self.mark_parameters(&operand, use_flag);
                }
                let _ = (length, extra_lengths, elements);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    self.mark_parameters(argument, use_flag);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn mark_parameter(&mut self, index: i32, use_flag: SummaryParameterUse) {
        if index >= 0 && self.parameter_uses.contains_key(&index) {
            if let Some(existing) = self.parameter_uses.get_mut(&index) {
                *existing |= use_flag;
            }
        }
    }

    pub(crate) fn add_read(&mut self, location: SummaryLocation) {
        let may_throw = matches!(
            location.kind,
            SummaryLocationKind::InstanceField | SummaryLocationKind::ArrayElement
        );
        self.reads.push(SummaryMemoryEffect::new(location.clone()));
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Read);
        self.order += 1;
        effect.location = Some(location);
        effect.may_throw = may_throw;
        self.ordered.push(effect);
    }

    pub(crate) fn add_write(&mut self, location: SummaryLocation, value: Option<SummaryValue>) {
        if matches!(&value, Some(value) if value.kind == SummaryValueKind::Unknown) {
            self.exact = false;
        }

        let may_throw = matches!(
            location.kind,
            SummaryLocationKind::InstanceField | SummaryLocationKind::ArrayElement
        );
        self.writes.push(SummaryMemoryEffect {
            location: location.clone(),
            value: value.clone(),
        });
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Write);
        self.order += 1;
        effect.location = Some(location);
        effect.value = value;
        effect.may_throw = may_throw;
        self.ordered.push(effect);
    }

    pub(crate) fn add_allocation(
        &mut self,
        ty: Option<TypeKey>,
        display_name: &str,
        inputs: Arc<[SummaryValue]>,
    ) {
        if !inputs.is_empty()
            && inputs
                .iter()
                .any(|value| value.kind == SummaryValueKind::Unknown)
        {
            self.exact = false;
        }

        self.allocations.push(SummaryAllocationEffect {
            ty: ty.clone(),
            display_name: Arc::from(display_name),
            inputs: inputs.clone(),
        });
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Allocate);
        self.order += 1;
        effect.ty = ty;
        effect.display_name = Some(Arc::from(display_name));
        effect.may_throw = true;
        effect.inputs = inputs;
        self.ordered.push(effect);
    }

    pub(crate) fn add_throw(
        &mut self,
        ty: Option<TypeKey>,
        display_name: &str,
        value: Option<SummaryValue>,
    ) {
        if matches!(&value, Some(value) if value.kind == SummaryValueKind::Unknown) {
            self.exact = false;
        }

        self.throws.push(SummaryThrowEffect {
            ty: ty.clone(),
            display_name: Arc::from(display_name),
            value: value.clone(),
        });
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Throw);
        self.order += 1;
        effect.value = value;
        effect.ty = ty;
        effect.display_name = Some(Arc::from(display_name));
        effect.may_throw = true;
        self.ordered.push(effect);
    }

    pub(crate) fn add_unknown(&mut self, display_name: &str) {
        self.exact = false;
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Unknown);
        self.order += 1;
        effect.display_name = Some(Arc::from(display_name));
        effect.may_throw = true;
        self.ordered.push(effect);
    }

    pub(crate) fn type_from(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    pub(crate) fn expression_key(expression: &SemanticExpression) -> String {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => format!("{{p:{index}}}"),
            SemanticExpressionKind::Local { id, .. } => format!("l:{id}"),
            SemanticExpressionKind::Constant { value, .. } => {
                format!("c:{}", Self::literal(value))
            }
            SemanticExpressionKind::Field { key, .. } => format!("f:{key}"),
            SemanticExpressionKind::ArrayElement { array, .. } => {
                format!("a:{}", Self::expression_key(array))
            }
            _ => expression_kind_name(expression).to_string(),
        }
    }

    pub(crate) fn literal(value: &ConstValue) -> String {
        super::method_summary::SummaryCanonical::literal(value)
    }
}

pub(crate) fn expression_kind_name(expression: &SemanticExpression) -> &'static str {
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
