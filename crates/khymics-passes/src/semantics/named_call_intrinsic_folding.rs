//! Port of `Khymics.Decompiler/Semantics/NamedCallIntrinsicFolding.cs`.

use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, TypeConstraint,
};
use khymics_core::model::MethodKey;

/// 把 `call.Get` / `call.build` 这类命名的 intrinsic 绑回一个 `Call`。
pub struct NamedCallIntrinsicFolding;

impl NamedCallIntrinsicFolding {
    pub fn try_bind(
        intrinsic_name: &str,
        mut arguments: Arc<[SemanticExpression]>,
        ty: TypeConstraint,
        evidence: khymics_core::evidence::EvidenceSet,
        method: Option<MethodKey>,
        dispatch: Option<CallDispatch>,
    ) -> Option<Arc<SemanticExpression>> {
        if !intrinsic_name.starts_with("call.") {
            return None;
        }
        let name = Self::try_bare_name(intrinsic_name)?;
        arguments = Self::strip_hidden_method_info(arguments);
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        if !arguments.is_empty() && Self::looks_like_instance_receiver(&arguments[0]) {
            receiver = Some(Arc::new(arguments[0].clone()));
            arguments = Arc::from(arguments[1..].to_vec());
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method,
                display_name: Arc::from(name.as_str()),
                receiver,
                arguments,
                dispatch: dispatch.unwrap_or(CallDispatch::Recovered),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
                inlined_field: None,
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
            ty,
            evidence,
        }))
    }

    pub fn try_bare_name(display: &str) -> Option<String> {
        let mut name = display;
        if let Some(rest) = name.strip_prefix("call.") {
            name = rest;
        }
        if let Some(separator) = name.rfind("::") {
            name = &name[separator + 2..];
        }
        if let Some(dot) = name.rfind('.') {
            name = &name[dot + 1..];
        }
        if !Self::is_simple_identifier(name) || Self::is_reserved_runtime_name(name) {
            return None;
        }
        Some(name.to_string())
    }

    pub fn is_managed_call_name(display: &str) -> bool {
        Self::try_bare_name(display).is_some()
    }

    pub fn is_reserved_runtime_name(name: &str) -> bool {
        if name.starts_with("__") || name.to_lowercase().starts_with("il2cpp_") {
            return true;
        }
        matches!(
            name,
            "unknown"
                | "indirect"
                | "box"
                | "unbox"
                | "object_new"
                | "compound"
                | "memcpy"
                | "memmove"
                | "memset"
                | "memcmp"
                | "modf"
                | "sincos"
                | "sincosf"
                | "exp2"
                | "exp2f"
                | "pow"
                | "powf"
                | "log"
                | "logf"
                | "log10"
                | "log10f"
                | "sqrt"
                | "sqrtf"
                | "fabs"
                | "fabsf"
                | "floor"
                | "floorf"
                | "ceil"
                | "ceilf"
                | "round"
                | "roundf"
                | "fmod"
                | "fmodf"
                | "ldexp"
                | "ldexpf"
                | "abort"
                | "raise"
                | "longjmp"
                | "setjmp"
                | "malloc"
                | "free"
                | "calloc"
                | "realloc"
        )
    }

    pub fn is_simple_identifier(name: &str) -> bool {
        let bytes = name.as_bytes();
        if bytes.is_empty() || !(bytes[0] == b'_' || bytes[0].is_ascii_alphabetic()) {
            return false;
        }
        bytes[1..]
            .iter()
            .all(|byte| *byte == b'_' || byte.is_ascii_alphanumeric())
    }

    fn strip_hidden_method_info(arguments: Arc<[SemanticExpression]>) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() || !Self::is_hidden_method_info(arguments.last().unwrap()) {
            return arguments;
        }
        Arc::from(arguments[..arguments.len() - 1].to_vec())
    }

    fn is_hidden_method_info(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("runtime.methodinfo") || name.starts_with("metadata.method:"))
    }

    fn is_type_info(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("typeof:") || name.starts_with("metadata.type:"))
    }

    fn looks_like_instance_receiver(expression: &SemanticExpression) -> bool {
        if Self::is_hidden_method_info(expression) || Self::is_type_info(expression) {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. } => {
                !matches!(
                    expression.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                )
            }
            SemanticExpressionKind::Field { .. } => !matches!(
                expression.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            ),
            SemanticExpressionKind::NewObject { .. } => true,
            SemanticExpressionKind::Call { .. } => matches!(
                expression.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
            ),
            SemanticExpressionKind::Unary { operator, .. } => {
                (operator.as_ref() == "as" || operator.as_ref() == "cast")
                    && matches!(expression.ty, TypeConstraint::ManagedReference { .. })
            }
            _ => false,
        }
    }
}
