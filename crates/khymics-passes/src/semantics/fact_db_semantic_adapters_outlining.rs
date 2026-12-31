//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.Outlining.cs`
//! (additional `impl FactDbSemanticAdapters` block; 供 CalleeOutlining 的只读查询面)。

use khymics_core::evidence::ProvenFact;
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::metadata::fact_models::{MethodDefinition, TypeDefinition, TypeModel};

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;

impl FactDbSemanticAdapters {
    pub fn outlining_type(&self, key: &TypeKey) -> Option<ProvenFact<TypeDefinition>> {
        self.match_unique_type(key)
    }

    pub fn outlining_type_at(&self, index: i32) -> Option<ProvenFact<TypeDefinition>> {
        self.type_definition(index)
    }

    pub fn outlining_type_key(&self, index: i32) -> Option<TypeKey> {
        self.type_key_for(index)
    }

    pub fn outlining_type_key_for_type_index(&self, type_index: i32) -> Option<TypeKey> {
        self.type_key_for_type_index(type_index)
    }

    pub fn outlining_type_model(&self, type_index: i32) -> Option<ProvenFact<TypeModel>> {
        self.type_model(type_index)
    }

    pub fn outlining_method(&self, key: &MethodKey) -> Option<MethodDefinition> {
        self.find_method(key).map(|found| found.value)
    }

    pub fn outlining_is_value_type(&self, definition: &TypeDefinition) -> bool {
        self.is_value_type_definition(definition)
    }

    pub fn outlining_is_enum(&self, definition: &TypeDefinition) -> bool {
        self.is_enum_type_definition(definition)
    }

    pub fn outlining_assembly(&self, type_index: i32) -> String {
        self.assembly_name_of(type_index)
    }

    /// 元数据驱动获取 C# 匿名类型（`<>f__AnonymousTypeN\`M`）构造函数的形参名列表。
    pub fn anonymous_type_properties(&self, key: &TypeKey, arity: i32) -> Option<Vec<String>> {
        use super::compiler_generated_names::CompilerGeneratedNames;
        use super::printed_generic_type_keys::PrintedGenericTypeKeys;

        if arity <= 0 {
            return None;
        }
        let mut definition = self.outlining_type(key);
        if definition.is_none() {
            let wanted =
                PrintedGenericTypeKeys::strip_arity(&CompilerGeneratedNames::nested_simple_name(
                    &PrintedGenericTypeKeys::normalize(key.clone()).name,
                ));
            for candidate in self.facts().types().values() {
                let t = &candidate.value;
                if !key.assembly.is_empty()
                    && !t.assembly_name.is_empty()
                    && t.assembly_name.as_str() != &*key.assembly
                {
                    continue;
                }
                let simple = PrintedGenericTypeKeys::strip_arity(
                    &CompilerGeneratedNames::nested_simple_name(&t.name),
                );
                if CompilerGeneratedNames::same(&simple, &wanted) {
                    definition = Some(candidate.clone());
                    break;
                }
            }
        }
        let definition = definition?;
        let end = definition.value.methods.start + definition.value.methods.count;
        let mut index = definition.value.methods.start;
        while index < end {
            if let Some(method) = self.method_definition(index) {
                if method.value.name == ".ctor"
                    && method.value.is_static != Some(true)
                    && method.value.parameter_names.len() as i32 == arity
                    && !method.value.parameter_names.is_empty()
                {
                    return Some(method.value.parameter_names.to_vec());
                }
            }
            index += 1;
        }
        None
    }
}
