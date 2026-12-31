//! Port of `Khymics.Decompiler/Semantics/ArraySetCallFolding.cs` (113 lines).
//!
//! NOTE(port): `SemanticReachability.KeepReachable` is Wave-0 foundation
//! (`super::semantic_reachability`), referenced by its C# signature.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct ArraySetCallFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 引用数组的 `stelem` 在 il2cpp 里经常是一次没绑上名字的调用。
pub struct ArraySetCallFolding;

impl ArraySetCallFolding {
    pub fn apply(method: SemanticMethod) -> ArraySetCallFoldingResult {
        let mut folded = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && let Some(store) = Self::try_element_store(value)
                {
                    folded += 1;
                    changed = true;
                    statements.push(store);
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            ArraySetCallFoldingResult { method, folded: 0 }
        } else {
            ArraySetCallFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn try_element_store(expression: &SemanticExpression) -> Option<SemanticStatement> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "call.unknown" || arguments.len() != 3 {
            return None;
        }
        let (array, index, value) = (&arguments[0], &arguments[1], &arguments[2]);
        let TypeConstraint::ManagedReference {
            ty: Some(array_type),
            ..
        } = &array.ty
        else {
            return None;
        };
        if !ManagedArrayType::is_array_key(array_type)
            || !Self::is_index(index)
            || !Self::element_accepts(array_type, value)
        {
            return None;
        }

        let element_type = value.ty.clone();
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::ArrayElement {
                        array: Arc::new(array.clone()),
                        index: Arc::new(index.clone()),
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    element_type,
                    expression.evidence.clone(),
                )),
                value: Arc::new(value.clone()),
            },
            evidence: expression.evidence.clone(),
        })
    }

    fn is_index(index: &SemanticExpression) -> bool {
        matches!(index.ty, TypeConstraint::Integer { .. })
            || SemanticConstants::try_int64(index).is_some()
    }

    fn element_accepts(array_type: &TypeKey, value: &SemanticExpression) -> bool {
        let name = &array_type.name;
        let Some(bracket) = name.find('[') else {
            return false;
        };
        if bracket == 0 {
            return false;
        }
        let element = &name[..bracket];
        if element == "Object" {
            return true;
        }
        match &value.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                key.name.as_ref() == element || key.name.as_ref() == "Object"
            }
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. } => matches!(
                element,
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
            ),
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => true,
            _ => false,
        }
    }
}
