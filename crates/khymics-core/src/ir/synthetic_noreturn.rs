//! Port of `Khymics.Decompiler/Ir/SyntheticNoreturn.cs`.

use super::semantic_ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};

/// Terminator lowering appends after a proven-noreturn call. The source has no
/// such statement and the emitter does not write it; if the structurer treated
/// it as "the next statement" it would block switch joins and fall-through
/// checks. The text is this repository's marker, independent of Unity /
/// metadata version.
pub struct SyntheticNoreturn;

impl SyntheticNoreturn {
    pub const MESSAGE_MARKER: &'static str = "以已证不返回的调用收尾";

    pub fn is_terminator(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Throw { value, .. } => Self::is_throw_value(value),
            _ => false,
        }
    }

    pub fn is_throw_value(value: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &value.kind
        else {
            return false;
        };

        if &*object_type.name != "InvalidOperationException" || arguments.len() != 1 {
            return false;
        }

        match Self::message_of(&arguments[0]) {
            Some(text) => text.contains(Self::MESSAGE_MARKER),
            None => false,
        }
    }

    fn message_of(expression: &SemanticExpression) -> Option<&str> {
        match &expression.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(text),
                ..
            } => Some(text.as_ref()),
            _ => None,
        }
    }
}
