//! Port of `Khymics.Decompiler/Semantics/ValueTypeAddressReceiverFolding.cs`.
//!
//! 值类型实例方法的 `this` 在 il2cpp 里是指向值的地址，不是值本身。
//! 2020–6000 的 ARM64 都这样：`Char.ToString` 入口先 `ldrh [x0]`。
//! script.json 把形参写成 `uint16_t __this`，调用点若把数组元素指针
//! 直接放进 x0，按值解释就会把指针当成字符。
//! 接收者已经是窄标量（寄存器里的 char / int）时不动。
//!
//! 游标表经 `ArrayAddressing::collect_byte_cursors` 取，标量游标元素经
//! `RuntimeStructureQueries::try_scalar_cursor_element` 解，可达性经
//! `SemanticReachability::keep_reachable` 收（均与 C# 同名调用对应）。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticMethod, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::array_addressing::ArrayAddressing;
use super::runtime_structure_queries::{ArrayByteCursor, RuntimeStructureQueries};
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Clone, Debug)]
pub struct ValueTypeAddressReceiverFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ValueTypeAddressReceiverFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct ValueTypeAddressReceiverFolding;

impl ValueTypeAddressReceiverFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueTypeAddressReceiverFoldingResult {
        let cursors: IndexMap<i32, ArrayByteCursor> = ArrayAddressing::collect_byte_cursors(&method)
            .into_iter()
            .map(|(id, c)| {
                (
                    id,
                    ArrayByteCursor {
                        index_id: c.index_id,
                        stride: c.stride,
                        origin: c.origin,
                        array: c.array.map(Arc::new),
                    },
                )
            })
            .collect();
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression| Self::rewrite(expression, lookup, &cursors, &folded),
                    false,
                );
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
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
            ValueTypeAddressReceiverFoldingResult::new(method, 0)
        } else {
            let kept = super::semantic_reachability::SemanticReachability::keep_reachable(
                &method, &rewritten,
            );
            ValueTypeAddressReceiverFoldingResult::new(kept, folded.get())
        }
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        cursors: &IndexMap<i32, ArrayByteCursor>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(callee),
            receiver: Some(receiver),
            ..
        } = &expression.kind
        else {
            return expression;
        };
        let declaring = &callee.declaring_type;
        if !Self::passes_this_by_address(declaring, lookup) {
            return expression;
        }

        let address = Self::peel_address(receiver);
        if Self::is_loaded_scalar(&address, cursors) {
            return expression;
        }

        let Some(element) =
            RuntimeStructureQueries::try_scalar_cursor_element(&address, &expression.evidence, Some(cursors), 0)
        else {
            return expression;
        };

        folded.set(folded.get() + 1);
        Self::with_receiver(&expression, element)
    }

    /// 已经是值本身：窄整数、浮点、常量、字段、数组元素。游标局部是地址。
    fn is_loaded_scalar(
        expression: &Arc<SemanticExpression>,
        cursors: &IndexMap<i32, ArrayByteCursor>,
    ) -> bool {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && cursors.contains_key(id)
        {
            return false;
        }

        matches!(
            expression.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Parameter { .. }
        ) || matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            || matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 64)
            || matches!(expression.ty, TypeConstraint::Enum { .. })
    }

    fn peel_address(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "cast" | "(char)" | "(int)") =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        current
    }

    fn passes_this_by_address(ty: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        if let Some(lookup) = lookup
            && let Some(is_value) = lookup.is_value_type(ty, None)
        {
            return is_value;
        }

        (ty.namespace.as_ref() == "System" || ty.namespace.is_empty())
            && matches!(
                ty.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Char"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "IntPtr"
                    | "UIntPtr"
            )
    }

    fn with_receiver(
        expression: &Arc<SemanticExpression>,
        receiver: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: _,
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
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: Some(receiver),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }
}
