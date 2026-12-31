//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.LinearPointers.cs`.
//!
//! Core helpers are called by their C# names (`operation_bits`,
//! `is_address_operand`, `pointer_arithmetic_type`, `value`, `output_type`,
//! `representative`, `web_size`, `operation_positions`, `definition`); the
//! sibling partials that define them land with the core session wave.

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, SsaOperation,
    TypeConstraint,
};

use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_scope::OriginScope;

use super::semantic_lowering_session::SemanticLoweringSession;

impl<'a> SemanticLoweringSession<'a> {
    /// 指针算术按线性形归一：直接写成 `ptr.add(那颗指针, 净位移)`，净位移是零就是那颗指针本身。
    pub(crate) fn canonical_pointer(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.outputs.len() != 1
            || operation.inputs.len() != 2
            || self.operation_bits(operation) != 64
        {
            return None;
        }
        let facts = OriginScope::current()?;
        if !std::ptr::eq(facts.method(), self.source) {
            return None;
        }
        let (root, offset) = facts.form_of(operation.outputs[0]).try_single_root()?;
        if !matches!(
            root.kind,
            OriginRootKind::Entry
                | OriginRootKind::Memory
                | OriginRootKind::Call
                | OriginRootKind::Phi
                | OriginRootKind::Select
        ) {
            return None;
        }
        // 已经是「那颗指针 ± 一个操作数」：照常写。
        if operation.inputs.contains(&root.value) {
            return None;
        }
        if !self.readable_at(root.value, operation) {
            return None;
        }

        let pointer = self.value(root.value);
        if !self.is_address_operand(&pointer.ty) {
            return None;
        }
        if offset == 0 {
            return Some(pointer);
        }

        let name = if offset > 0 { "+" } else { "-" };
        let distance = SemanticExpression::constant(
            ConstValue::I64(offset.abs()),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: operation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            operation.evidence.clone(),
        );
        let distance_arc = Arc::new(distance);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(if offset > 0 {
                    "ptr.add"
                } else {
                    "ptr.subtract"
                }),
                arguments: Arc::from(vec![(*pointer).clone(), (*distance_arc).clone()]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: self.pointer_arithmetic_type(
                name,
                &pointer,
                &distance_arc,
                self.output_type(operation),
            ),
            evidence: operation.evidence.clone(),
        }))
    }

    /// 在 `use` 处按变量读 `value`，读到的还是这一版：只认没有合并过的，
    /// 或同一块里中间没有别的版本定义的。
    fn readable_at(
        &self,
        value: khymics_core::ir::SsaValueId,
        use_operation: &SsaOperation,
    ) -> bool {
        if self.coalesced.is_empty() {
            return true;
        }
        let variable = self.representative(value);
        if self.web_size(variable) <= 1 {
            return true;
        }
        self.ensure_operation_positions();
        let positions_guard = self.operation_positions.borrow();
        let Some(positions) = positions_guard.as_ref() else {
            return false;
        };
        let Some(definition) = self.definition(value) else {
            return false;
        };
        let Some(start) = positions.get(&(definition as *const SsaOperation as usize)) else {
            return false;
        };
        let Some(end) = positions.get(&(use_operation as *const SsaOperation as usize)) else {
            return false;
        };
        if start.0 != end.0 || start.1 >= end.1 {
            return false;
        }
        let operations = &self.source.blocks[&start.0].operations;
        for index in (start.1 + 1)..end.1 {
            for output in operations[index as usize].outputs.iter() {
                if *output != value && self.representative(*output) == variable {
                    return false;
                }
            }
        }
        true
    }
}
