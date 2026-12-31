//! Port of `MethodSummaryBuilder.Expressions.cs`：`SummaryBuildSession` 的附加 impl。

use std::sync::Arc;

use khymics_core::ir::{CallDispatch, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::TypeKey;

use super::method_summary::{
    MethodEffectKind, OrderedMethodEffect, SummaryCallEffect, SummaryLocation, SummaryLocationKind,
    SummaryParameterUse, SummaryValue, SummaryValueKind,
};
use super::method_summary_builder::SummaryBuildSession;
use super::runtime_operations::RuntimeOperation;

impl SummaryBuildSession<'_> {
    pub(crate) fn visit_expression(&mut self, expression: &SemanticExpression) {
        self.observe(&expression.evidence);
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } => {}
            SemanticExpressionKind::Parameter { index, .. } => {
                let index = *index;
                self.mark_parameter(index, SummaryParameterUse::READ);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } => {
                let (left, right) = (left.clone(), right.clone());
                self.visit_expression(&left);
                self.visit_expression(&right);
                if is_potentially_throwing_binary(operator) {
                    let label = format!("binary:{operator}");
                    self.add_unknown(&label);
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let operand = operand.clone();
                self.visit_expression(&operand);
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let receiver = receiver.clone();
                self.visit_expression(&receiver);
                let location = self.location_for_field(expression);
                self.add_read(location);
            }
            SemanticExpressionKind::Field { receiver: None, .. } => {
                let location = self.location_for_field(expression);
                self.add_read(location);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let (array, index, second) = (array.clone(), index.clone(), second.clone());
                self.visit_expression(&array);
                self.visit_expression(&index);
                if let Some(trailing) = &second {
                    self.visit_expression(trailing);
                }
                let location = self.location_for_array(expression);
                self.add_read(location);
            }
            SemanticExpressionKind::Call { .. } => {
                self.visit_call(expression);
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => {
                for argument in arguments.iter() {
                    self.visit_expression(argument);
                    self.mark_parameters(argument, SummaryParameterUse::ESCAPES);
                }
                let inputs: Arc<[SummaryValue]> = Arc::from(
                    arguments
                        .iter()
                        .map(|argument| self.describe_value(argument))
                        .collect::<Vec<_>>(),
                );
                self.add_allocation(Some(object_type.clone()), &object_type.full_name(), inputs);
            }
            SemanticExpressionKind::NewArray {
                element_type,
                elements,
                ..
            } => {
                for operand in expression.operands() {
                    self.visit_expression(&operand);
                }

                // 存进初始化器的值跟存进数组元素一样逃出去了。
                for element in elements.iter() {
                    let element_arc = Arc::new(element.clone());
                    self.mark_parameters(&element_arc, SummaryParameterUse::ESCAPES);
                }

                let commas = ",".repeat((expression.new_array_rank() - 1).max(0) as usize);
                let display = format!("{}[{commas}]", element_type.full_name());
                let inputs: Arc<[SummaryValue]> = Arc::from(
                    expression
                        .lengths()
                        .iter()
                        .map(|length| self.describe_value(length))
                        .collect::<Vec<_>>(),
                );
                self.add_allocation(Some(element_type.clone()), &display, inputs);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    self.visit_expression(argument);
                }
                self.visit_runtime_intrinsic(expression);
            }
            SemanticExpressionKind::Unknown { reason, .. } => {
                let label = format!("unknown:{reason}");
                self.add_unknown(&label);
            }
            _ => {
                let label = format!(
                    "expression:{}",
                    super::method_summary_builder_effects::expression_kind_name(expression)
                );
                self.add_unknown(&label);
            }
        }
    }

    fn visit_call(&mut self, expression: &SemanticExpression) {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            ..
        } = &expression.kind
        else {
            return;
        };
        let (method, display_name, dispatch) = (method.clone(), display_name.clone(), *dispatch);
        let arguments_snapshot: Vec<SemanticExpression> = arguments.to_vec();
        let receiver_snapshot = receiver.clone();

        if let Some(receiver) = &receiver_snapshot {
            self.visit_expression(receiver);
            self.mark_parameters(receiver, SummaryParameterUse::PASSED_TO_CALL);
        }

        for argument in arguments_snapshot.iter() {
            let argument_arc = Arc::new(argument.clone());
            self.visit_expression(&argument_arc);
            self.mark_parameters(
                &argument_arc,
                SummaryParameterUse::PASSED_TO_CALL | SummaryParameterUse::ESCAPES,
            );
        }

        let receiver_value = receiver_snapshot
            .as_ref()
            .map(|receiver| self.describe_value(receiver));
        let argument_values: Arc<[SummaryValue]> = Arc::from(
            arguments_snapshot
                .iter()
                .map(|argument| self.describe_value(&Arc::new(argument.clone())))
                .collect::<Vec<_>>(),
        );
        if matches!(&receiver_value, Some(value) if value.kind == SummaryValueKind::Unknown)
            || argument_values
                .iter()
                .any(|value| value.kind == SummaryValueKind::Unknown)
        {
            self.exact = false;
        }

        self.calls.push(SummaryCallEffect {
            target: method.clone(),
            display_name: display_name.clone(),
            dispatch,
            may_throw: true,
            receiver: receiver_value.clone(),
            arguments: argument_values.clone(),
        });
        let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Call);
        self.order += 1;
        effect.call_target = method.clone();
        effect.display_name = Some(display_name);
        effect.dispatch = Some(dispatch);
        effect.may_throw = true;
        effect.receiver = receiver_value;
        effect.inputs = argument_values;
        self.ordered.push(effect);
        if method.is_none() {
            self.exact = false;
        }
    }

    fn visit_runtime_intrinsic(&mut self, expression: &SemanticExpression) {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return;
        };
        self.exact = false;
        let Some(operation) = expression.runtime_operation() else {
            let label = format!("intrinsic:{name}");
            self.add_unknown(&label);
            return;
        };

        match operation {
            RuntimeOperation::ObjectNew | RuntimeOperation::ArrayNew | RuntimeOperation::Box => {
                let inputs: Arc<[SummaryValue]> = Arc::from(
                    arguments
                        .iter()
                        .map(|argument| self.describe_value(argument))
                        .collect::<Vec<_>>(),
                );
                self.add_allocation(Self::type_from(&expression.ty), name, inputs);
            }
            RuntimeOperation::Throw => {
                let value = arguments
                    .first()
                    .map(|argument| self.describe_value(argument));
                self.add_throw(Self::type_from(&expression.ty), name, value);
            }
            RuntimeOperation::WriteBarrier => {
                self.add_write(
                    SummaryLocation::with_identity(SummaryLocationKind::UnknownHeap, name.clone()),
                    None,
                );
            }
            RuntimeOperation::Virtual
            | RuntimeOperation::Interface
            | RuntimeOperation::Delegate => {
                let dispatch = match operation {
                    RuntimeOperation::Virtual => CallDispatch::Virtual,
                    RuntimeOperation::Interface => CallDispatch::Interface,
                    _ => CallDispatch::Delegate,
                };
                self.calls.push(SummaryCallEffect {
                    target: None,
                    display_name: name.clone(),
                    dispatch,
                    may_throw: true,
                    receiver: None,
                    arguments: Arc::from(Vec::<SummaryValue>::new()),
                });
                let mut effect = OrderedMethodEffect::new(self.order, MethodEffectKind::Call);
                self.order += 1;
                effect.display_name = Some(name.clone());
                effect.dispatch = Some(dispatch);
                effect.may_throw = true;
                self.ordered.push(effect);
            }
            RuntimeOperation::ClassInit
            | RuntimeOperation::TypeInit
            | RuntimeOperation::MetadataInit => {
                self.add_write(
                    SummaryLocation::with_identity(SummaryLocationKind::UnknownHeap, name.clone()),
                    None,
                );
            }
            RuntimeOperation::Rgctx | RuntimeOperation::FieldData => {
                self.add_read(SummaryLocation::with_identity(
                    SummaryLocationKind::UnknownHeap,
                    name.clone(),
                ));
            }
            _ => {
                let label = format!("runtime:{}", operation.canonical_name());
                self.add_unknown(&label);
            }
        }
    }

    pub(crate) fn describe_value(&mut self, expression: &SemanticExpression) -> SummaryValue {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => SummaryValue::parameter(*index),
            SemanticExpressionKind::Local { id, .. } => match self.local_origins.get(id) {
                Some(origin) => origin.clone(),
                None => SummaryValue::new(SummaryValueKind::Unknown),
            },
            SemanticExpressionKind::Constant { value, .. } => SummaryValue {
                kind: SummaryValueKind::Constant,
                parameter_index: None,
                location: None,
                ty: None,
                literal: Some(Arc::from(Self::literal(value))),
            },
            SemanticExpressionKind::Field { .. } => SummaryValue {
                kind: SummaryValueKind::Location,
                parameter_index: None,
                location: Some(self.location_for_field(expression)),
                ty: None,
                literal: None,
            },
            SemanticExpressionKind::ArrayElement { .. } => SummaryValue {
                kind: SummaryValueKind::Location,
                parameter_index: None,
                location: Some(self.location_for_array(expression)),
                ty: None,
                literal: None,
            },
            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. } => {
                self.describe_computed(expression)
            }
            SemanticExpressionKind::NewObject { object_type, .. } => SummaryValue {
                kind: SummaryValueKind::Allocated,
                parameter_index: None,
                location: None,
                ty: Some(object_type.clone()),
                literal: None,
            },
            SemanticExpressionKind::NewArray { element_type, .. } => SummaryValue {
                kind: SummaryValueKind::Allocated,
                parameter_index: None,
                location: None,
                ty: Some(element_type.clone()),
                literal: Some(Arc::from("array")),
            },
            SemanticExpressionKind::Call {
                method,
                display_name,
                ..
            } => SummaryValue {
                kind: SummaryValueKind::CallResult,
                parameter_index: None,
                location: None,
                ty: Self::type_from(&expression.ty),
                literal: Some(Arc::from(
                    method
                        .as_ref()
                        .map(|method| method.to_string())
                        .unwrap_or_else(|| display_name.to_string()),
                )),
            },
            _ => SummaryValue::new(SummaryValueKind::Unknown),
        }
    }

    pub(crate) fn location_for_field(
        &mut self,
        expression: &SemanticExpression,
    ) -> SummaryLocation {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &expression.kind
        else {
            return SummaryLocation::new(SummaryLocationKind::UnknownHeap);
        };
        if *is_static {
            return SummaryLocation::with_field(SummaryLocationKind::StaticField, key.clone());
        }

        SummaryLocation {
            kind: SummaryLocationKind::InstanceField,
            root_parameter: receiver
                .as_ref()
                .and_then(|receiver| self.root_parameter(receiver)),
            field: Some(key.clone()),
            identity: receiver
                .as_ref()
                .map(|receiver| Arc::from(Self::expression_key(receiver))),
        }
    }

    pub(crate) fn location_for_array(
        &mut self,
        expression: &SemanticExpression,
    ) -> SummaryLocation {
        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } = &expression.kind
        else {
            return SummaryLocation::new(SummaryLocationKind::UnknownHeap);
        };
        SummaryLocation {
            kind: SummaryLocationKind::ArrayElement,
            root_parameter: self.root_parameter(array),
            field: None,
            identity: Some(Arc::from(format!(
                "{}[{}{}]",
                Self::expression_key(array),
                Self::expression_key(index),
                second
                    .as_ref()
                    .map(|trailing| format!(",{}", Self::expression_key(trailing)))
                    .unwrap_or_default()
            ))),
        }
    }

    fn root_parameter(&self, expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            SemanticExpressionKind::Local { id, .. } => match self.local_origins.get(id) {
                Some(value) if value.kind == SummaryValueKind::Parameter => value.parameter_index,
                _ => None,
            },
            _ => None,
        }
    }
}

fn is_potentially_throwing_binary(operation: &str) -> bool {
    matches!(operation, "/" | "/u" | "divide" | "remainder")
}

#[allow(dead_code)]
fn _typeconstraint_marker(_: &TypeConstraint) {}

#[allow(dead_code)]
fn _typekey_marker(_: &TypeKey) {}
