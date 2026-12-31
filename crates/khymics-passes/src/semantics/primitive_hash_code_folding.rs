//! Fold `Int32`/`Int16`/`UInt16`/`Byte`/`SByte.GetHashCode()` to the receiver.
//!
//! These primitive `GetHashCode` implementations return the value itself, so the
//! call is an identity operation and can be removed without changing behavior.

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticMethod, Signedness, TypeConstraint,
};

pub struct PrimitiveHashCodeFolding;

impl PrimitiveHashCodeFolding {
    pub fn apply(mut method: SemanticMethod) -> SemanticMethod {
        let folded = Cell::new(0i32);
        let original = method.blocks.clone();
        for (block, source) in method.blocks.iter_mut().zip(original.iter()) {
            let statements: Vec<_> = source
                .statements
                .iter()
                .map(|statement| {
                    SemanticExpressionRewrite::statement_reads(
                        statement,
                        &|expression| {
                            if let Some(replacement) = Self::fold(expression.clone()) {
                                folded.set(folded.get() + 1);
                                replacement
                            } else {
                                expression
                            }
                        },
                        false,
                    )
                })
                .collect();
            if statements.as_slice() != source.statements.as_ref() {
                *block = SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    source.exception_successors.clone(),
                );
            }
        }
        let _ = folded.get();
        method
    }

    fn fold(expression: Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !arguments.is_empty()
            || matches!(
                dispatch,
                CallDispatch::Virtual
                    | CallDispatch::Interface
                    | CallDispatch::Base
                    | CallDispatch::Delegate
            )
        {
            return None;
        }
        let name = method
            .as_ref()
            .map(|method| method.name.as_ref())
            .unwrap_or(display_name.as_ref());
        let bare = name.rsplit('.').next().unwrap_or(name);
        if bare != "GetHashCode" {
            return None;
        }
        let receiver = receiver.as_ref()?;
        if !Self::is_identity_integer(&receiver.ty) {
            return None;
        }
        if let Some(method) = method.as_ref() {
            let declaring = method.declaring_type.name.as_ref();
            if !matches!(declaring, "Int32" | "Int16" | "UInt16" | "Byte" | "SByte") {
                return None;
            }
        }
        Some(receiver.clone())
    }

    fn is_identity_integer(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness,
                is_character: false,
                ..
            } => match (*width, *signedness) {
                (32, Signedness::Signed)
                | (16, Signedness::Signed | Signedness::Unsigned)
                | (8, Signedness::Signed | Signedness::Unsigned) => true,
                _ => false,
            },
            TypeConstraint::Enum { underlying, .. } => Self::is_identity_integer(underlying),
            TypeConstraint::ManagedValue { ty, .. } => {
                (ty.namespace.is_empty() || ty.namespace.as_ref() == "System")
                    && matches!(ty.name.as_ref(), "Int32" | "Int16" | "UInt16" | "Byte" | "SByte")
            }
            _ => false,
        }
    }
}
