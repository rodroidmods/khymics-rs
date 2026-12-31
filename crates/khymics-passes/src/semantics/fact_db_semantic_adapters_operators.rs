//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.Operators.cs`
//! (additional `impl FactDbSemanticAdapters` block; `IOperatorDeclarationLookup`
//! 与 `IMethodDeclarationLookup` 的面——固有方法为实现体，trait 面在本文件尾
//! 委托到固有面，与 C# partial 类的实现声明一致)。

use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::float_bit_pattern_folding::IMethodDeclarationLookup as FloatMethodDeclarationLookup;
use super::operator_declarations::{IMethodDeclarationLookup, IOperatorDeclarationLookup};
use super::vector3_magnitude_folding::IMethodDeclarationLookup as MagnitudeMethodDeclarationLookup;

impl FactDbSemanticAdapters {
    /// `DeclaresMethod`：声明类型上有没有参数个数/形状对得上的方法。
    pub fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        let Some(definition) = self.match_unique_type(owner) else {
            return false;
        };
        let mut index = definition.value.methods.start;
        let end = definition.value.methods.start + definition.value.methods.count;
        while index < end {
            if let Some(candidate) = self.facts().methods().get(&index)
                && candidate.value.name == name
                && (candidate.value.is_static == Some(true)) == is_static
                && candidate.value.parameter_type_indices.len() == parameters.len()
                && parameters.iter().enumerate().all(|(slot, expected)| {
                    parameter_matches(expected, candidate.value.parameter_type_indices[slot], self)
                })
            {
                return true;
            }
            index += 1;
        }
        false
    }

    /// `DeclaresOperator`：静态、返回本类型、参数形状对得上的运算符。
    pub fn declares_operator(
        &self,
        owner: &TypeKey,
        name: &str,
        operands: &[Option<TypeConstraint>],
    ) -> bool {
        let Some(definition) = self.match_unique_type(owner) else {
            return false;
        };
        let mut index = definition.value.methods.start;
        let end = definition.value.methods.start + definition.value.methods.count;
        while index < end {
            if let Some(candidate) = self.facts().methods().get(&index)
                && candidate.value.name == name
                && candidate.value.is_static == Some(true)
                && candidate.value.parameter_type_indices.len() == operands.len()
                && candidate.value.return_type_index.is_some_and(|returned| {
                    let declared = self
                        .type_from_index(returned, khymics_core::evidence::EvidenceSet::empty());
                    is_type_of(&declared, &definition.value)
                })
                && operands.iter().enumerate().all(|(slot, expected)| {
                    parameter_matches(expected, candidate.value.parameter_type_indices[slot], self)
                })
            {
                return true;
            }
            index += 1;
        }
        false
    }
}

impl IOperatorDeclarationLookup for FactDbSemanticAdapters {
    fn declares_operator(
        &self,
        owner: &TypeKey,
        name: &str,
        operands: &[Option<TypeConstraint>],
    ) -> bool {
        FactDbSemanticAdapters::declares_operator(self, owner, name, operands)
    }
}

impl IMethodDeclarationLookup for FactDbSemanticAdapters {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        FactDbSemanticAdapters::declares_method(self, owner, name, is_static, parameters)
    }
}

impl FloatMethodDeclarationLookup for FactDbSemanticAdapters {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        FactDbSemanticAdapters::declares_method(self, owner, name, is_static, parameters)
    }
}

impl MagnitudeMethodDeclarationLookup for FactDbSemanticAdapters {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool {
        FactDbSemanticAdapters::declares_method(self, owner, name, is_static, parameters)
    }
}

fn parameter_matches(
    expected: &Option<TypeConstraint>,
    declared_index: i32,
    adapters: &FactDbSemanticAdapters,
) -> bool {
    let declared =
        adapters.type_from_index(declared_index, khymics_core::evidence::EvidenceSet::empty());
    match expected {
        None => matches!(
            declared,
            TypeConstraint::ManagedReference { ty: Some(_), .. }
        ),
        Some(TypeConstraint::Float { width, .. }) => matches!(
            &declared, TypeConstraint::Float { width: declared_width, .. } if declared_width == width
        ),
        Some(TypeConstraint::Integer { width, .. }) => matches!(
            &declared, TypeConstraint::Integer { width: declared_width, .. } if declared_width == width
        ),
        Some(TypeConstraint::ManagedValue {
            ty: expected_key, ..
        }) => matches!(
            &declared,
            TypeConstraint::ManagedValue { ty: actual, .. }
                if actual.name == expected_key.name && actual.namespace == expected_key.namespace
        ),
        Some(_) => false,
    }
}

fn is_type_of(
    ty: &TypeConstraint,
    definition: &khymics_frontend::metadata::fact_models::TypeDefinition,
) -> bool {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. }
        | TypeConstraint::ManagedValue { ty: key, .. } => {
            key.name.as_ref() == definition.name && key.namespace.as_ref() == definition.namespace
        }
        _ => false,
    }
}
