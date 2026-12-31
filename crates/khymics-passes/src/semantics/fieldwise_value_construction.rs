//! Port of `Khymics.Decompiler/Semantics/FieldwiseValueConstruction.cs` (159 lines).
//!
//! 值类型的按字段打包 `new T(a, b, …)` 只在 T 真有这个元数的实例构造函数时才是合法 C#；
//! 没有时改写成对象初始化器 `new T { f0 = a, f1 = b, … }`。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticMethod, SemanticStatement, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{IConstructorSignatureLookup, IInstanceFieldLookup};
use super::value_image_decoding::ValueImageDecoding;

#[derive(Debug)]
pub struct FieldwiseValueConstructionResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FieldwiseValueConstruction;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Other,
    Float32,
    Float64,
    Integral,
    Reference,
    Value,
}

impl FieldwiseValueConstruction {
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> FieldwiseValueConstructionResult {
        let (Some(fields), Some(constructors)) = (fields, constructors) else {
            return FieldwiseValueConstructionResult { method, folded: 0 };
        };

        let mut folded = 0;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let count = Cell::new(0);
                let rewritten = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::rewrite(expression, fields, constructors, &count)
                    },
                    false,
                );
                if count.get() > 0 && rewritten != *statement {
                    folded += count.get();
                    let statements = statements.get_or_insert_with(|| block.statements.to_vec());
                    statements[index] = rewritten;
                }
            }
            blocks.push(match statements {
                Some(statements) => SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
                None => block.clone(),
            });
        }

        if folded == 0 {
            FieldwiseValueConstructionResult { method, folded: 0 }
        } else {
            FieldwiseValueConstructionResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        fields: &dyn IInstanceFieldLookup,
        constructors: &dyn IConstructorSignatureLookup,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if !members.is_empty()
            || !matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            || arguments.is_empty()
            || !ValueImageDecoding::is_aggregate(object_type, fields, None)
            || constructors.has_instance_constructor(object_type, arguments.len() as i32)
                != Some(false)
        {
            return expression;
        }
        let Some(layout) = fields.value_type_instance_fields(object_type, None) else {
            return expression;
        };
        if layout.len() < arguments.len() {
            return expression;
        }
        for (index, argument) in arguments.iter().enumerate() {
            if !Self::fits(argument, &layout[index].ty) {
                return expression;
            }
        }

        let kept: Vec<usize> = (0..arguments.len())
            .filter(|index| !Self::is_zero(&arguments[*index]))
            .collect();
        folded.set(folded.get() + 1);
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(
                    kept.iter()
                        .map(|index| arguments[*index].clone())
                        .collect::<Vec<_>>(),
                ),
                parameter_types: Arc::from(
                    kept.iter()
                        .map(|index| layout[*index].ty.clone())
                        .collect::<Vec<_>>(),
                ),
                members: Arc::from(
                    kept.iter()
                        .map(|index| layout[*index].key.clone())
                        .collect::<Vec<_>>(),
                ),
                collection_items: Arc::from(Vec::new()),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        ))
    }

    /// 实参能不能是这个字段的值。
    fn fits(argument: &SemanticExpression, field: &TypeConstraint) -> bool {
        match (Self::kind(field), Self::kind(&argument.ty)) {
            (Shape::Float32, Shape::Float32) | (Shape::Float64, Shape::Float64) => true,
            (Shape::Integral, Shape::Integral) => true,
            (Shape::Reference, Shape::Reference) => true,
            (Shape::Reference, _) => matches!(
                &argument.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    ..
                }
            ),
            (Shape::Value, Shape::Value) => {
                let TypeConstraint::ManagedValue { ty: expected, .. } = field else {
                    return false;
                };
                let TypeConstraint::ManagedValue { ty: actual, .. } = &argument.ty else {
                    return false;
                };
                TypeKey::same_definition(expected, actual)
            }
            _ => false,
        }
    }

    fn kind(ty: &TypeConstraint) -> Shape {
        match ty {
            TypeConstraint::Float { width: 32, .. } => Shape::Float32,
            TypeConstraint::Float { width: 64, .. } => Shape::Float64,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => Shape::Integral,
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Shape::Reference,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.generic_arguments.is_empty() =>
            {
                match key.name.as_ref() {
                    "Single" => Shape::Float32,
                    "Double" => Shape::Float64,
                    "Boolean" | "Char" | "Byte" | "SByte" | "Int16" | "UInt16" | "Int32"
                    | "UInt32" | "Int64" | "UInt64" | "IntPtr" | "UIntPtr" => Shape::Integral,
                    _ => Shape::Value,
                }
            }
            TypeConstraint::ManagedValue { .. } => Shape::Value,
            _ => Shape::Other,
        }
    }

    fn is_zero(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            } => true,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(false),
                ..
            } => true,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => *single == 0.0 && !single.is_sign_negative(),
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => *wide == 0.0 && !wide.is_sign_negative(),
            SemanticExpressionKind::Constant { value, .. }
                if !matches!(
                    value,
                    ConstValue::F32(_)
                        | ConstValue::F64(_)
                        | ConstValue::Str(_)
                        | ConstValue::Bool(_)
                ) =>
            {
                SemanticConstants::try_int64_value(value) == Some(0)
            }
            _ => false,
        }
    }
}
