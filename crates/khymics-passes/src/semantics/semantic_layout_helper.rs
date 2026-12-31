//! Port of `Khymics.Decompiler/Semantics/Core/SemanticLayoutHelper.cs` (the
//! pointer-width / CoreLib subset used by the semantic passes).
//!
//! `ResolvePointerSize` / `CoreLibAssembly` / stack-pointer register names.
//! C# reads `method.Abi`; Rust stores the target ABI in the thread-local
//! `call_abi` scope, so the fallback goes through `call_abi::current_architecture`.

use khymics_core::ir::{SemanticExpressionWalk, SemanticMethod, TypeConstraint};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::call_abi;

use super::semantic_resolvers::IInstanceFieldLookup;

pub struct SemanticLayoutHelper;

impl SemanticLayoutHelper {
    pub fn resolve_pointer_size(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> i32 {
        let _ = method;
        if let Some(lookup) = lookup
            && let Some(static_lookup) = lookup.static_fields_lookup()
            && let Some(pointer_size) = static_lookup.pointer_size()
            && pointer_size > 0
            && pointer_size <= i32::MAX as i64
        {
            return pointer_size as i32;
        }

        if call_abi::is_arm32() { 4 } else { 8 }
    }

    pub fn core_lib_assembly(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> String {
        let declaring_assembly = method.method.declaring_type.assembly.as_ref();
        if TypeKey::is_core_lib_assembly(declaring_assembly) {
            return declaring_assembly.to_string();
        }

        if let Some(ret) = managed_type_of(&method.return_type)
            && TypeKey::is_core_lib_assembly(ret.assembly.as_ref())
        {
            return ret.assembly.to_string();
        }

        for parameter in method.parameters.iter() {
            if let Some(param_type) = managed_type_of(&parameter.ty)
                && TypeKey::is_core_lib_assembly(param_type.assembly.as_ref())
            {
                return param_type.assembly.to_string();
            }
        }

        for block in method.blocks.iter() {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let Some(expr_type) = managed_type_of(&expression.ty)
                        && TypeKey::is_core_lib_assembly(expr_type.assembly.as_ref())
                    {
                        return expr_type.assembly.to_string();
                    }
                }
            }
        }

        if lookup.is_some_and(|lookup| lookup.runtime_structure_facts_lookup().is_some()) {
            "System.Private.CoreLib.dll".to_string()
        } else {
            "mscorlib.dll".to_string()
        }
    }

    pub fn resolve_object_header_size(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        pointer_size: Option<i32>,
    ) -> i32 {
        if let Some(pointer_size) = pointer_size
            && pointer_size > 0
        {
            return pointer_size * 2;
        }
        Self::resolve_pointer_size(method, lookup) * 2
    }

    pub fn is_stack_pointer_register(name: Option<&str>) -> bool {
        name.is_some_and(|name| {
            matches!(
                name.trim().to_ascii_lowercase().as_str(),
                "sp" | "wsp" | "rsp" | "esp" | "spl" | "r13" | "x31"
            )
        })
    }

    pub fn is_pointer_sized_integer(ty: &TypeConstraint, pointer_size: i32) -> bool {
        matches!(ty, TypeConstraint::Integer { width, .. } if *width == pointer_size * 8)
    }
}

fn managed_type_of(ty: &TypeConstraint) -> Option<&TypeKey> {
    match ty {
        TypeConstraint::ManagedReference { ty: Some(key), .. }
        | TypeConstraint::ManagedValue { ty: key, .. }
        | TypeConstraint::ManagedByRef { ty: Some(key), .. }
        | TypeConstraint::Enum { ty: key, .. } => Some(key),
        _ => None,
    }
}

