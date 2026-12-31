//! Port of `Khymics.Decompiler/Model/ManagedTypeParser.cs`.

use crate::evidence::EvidenceSet;
use crate::ir::machine_ir::MemoryRegion;
use crate::ir::type_constraints::{Signedness, TypeConstraint};
use crate::model::TypeKey;

pub struct ManagedTypeParser;

impl ManagedTypeParser {
    pub fn parse(name: Option<&str>, evidence: Option<&EvidenceSet>) -> TypeConstraint {
        let source = evidence.cloned().unwrap_or_else(EvidenceSet::empty);
        let Some(name) = name else {
            return TypeConstraint::unknown(source);
        };
        if name.trim().is_empty() {
            return TypeConstraint::unknown(source);
        }

        let normalized = name.trim();
        match normalized {
            "void" => TypeConstraint::ManagedValue {
                ty: TypeKey::new("System.Private.CoreLib", "System", "Void"),
                evidence: source,
            },
            "bool" | "System.Boolean" => Self::integer(1, Signedness::Unsigned, source, false),
            "int8_t" | "sbyte" | "System.SByte" => {
                Self::integer(8, Signedness::Signed, source, false)
            }
            "uint8_t" | "byte" | "System.Byte" => {
                Self::integer(8, Signedness::Unsigned, source, false)
            }
            "int16_t" | "short" | "System.Int16" => {
                Self::integer(16, Signedness::Signed, source, false)
            }
            "uint16_t" | "ushort" | "System.UInt16" => {
                Self::integer(16, Signedness::Unsigned, source, false)
            }
            "char" | "Il2CppChar" | "System.Char" => {
                Self::integer(16, Signedness::Unsigned, source, true)
            }
            "int32_t" | "int" | "System.Int32" => {
                Self::integer(32, Signedness::Signed, source, false)
            }
            "uint32_t" | "uint" | "System.UInt32" => {
                Self::integer(32, Signedness::Unsigned, source, false)
            }
            "int64_t" | "long" | "System.Int64" => {
                Self::integer(64, Signedness::Signed, source, false)
            }
            "uint64_t" | "ulong" | "System.UInt64" => {
                Self::integer(64, Signedness::Unsigned, source, false)
            }
            "float" | "System.Single" => TypeConstraint::Float {
                width: 32,
                evidence: source,
            },
            "double" | "System.Double" => TypeConstraint::Float {
                width: 64,
                evidence: source,
            },
            "intptr_t" | "System.IntPtr" => TypeConstraint::NativePointer {
                pointee: None,
                address_space: MemoryRegion::UnknownHeap,
                evidence: source,
            },
            "uintptr_t" | "System.UIntPtr" => TypeConstraint::NativePointer {
                pointee: None,
                address_space: MemoryRegion::UnknownHeap,
                evidence: source,
            },
            "System_String_o*" | "string" | "System.String" => TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
                evidence: source,
            },
            "Il2CppObject*" | "object" | "System.Object" => TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("System.Private.CoreLib", "System", "Object")),
                evidence: source,
            },
            _ => Self::parse_named(normalized, &source),
        }
    }

    pub fn parse_type_key(name: &str) -> TypeKey {
        Self::parse_type_key_with_assembly(name, "Assembly-CSharp")
    }

    pub fn parse_type_key_with_assembly(name: &str, assembly: &str) -> TypeKey {
        let cleaned = Self::clean(name);
        match cleaned.rfind('.') {
            None => TypeKey::new(assembly, "", cleaned),
            Some(split) => TypeKey::new(assembly, &cleaned[..split], &cleaned[split + 1..]),
        }
    }

    fn parse_named(name: &str, evidence: &EvidenceSet) -> TypeConstraint {
        let by_ref = name.ends_with('&');
        let pointer = name.ends_with('*');
        if by_ref {
            let cleaned = Self::clean(name);
            return TypeConstraint::ManagedByRef {
                ty: Some(Self::parse_type_key(&cleaned)),
                evidence: evidence.clone(),
                direction: crate::ir::type_constraints::ByRefDirection::Ref,
                erased_reference: false,
            };
        }

        if pointer {
            let inner = name[..name.len() - 1].trim_end();
            // IL2CPP C++ managed-object pointers end in `_o*` / `_array*`
            // (`UnityEngine_Transform_o*`, `System_Int32_array*`) and mean a
            // reference type; other C/C# native pointers (`void*`, `byte*`,
            // `int*`, `double**`, `MyStruct*`) stay `NativePointer(pointee)`.
            let is_il2cpp_object_pointer = inner.ends_with("_o") || inner.ends_with("_array");
            if !is_il2cpp_object_pointer {
                if inner == "void" || inner == "System.Void" {
                    return TypeConstraint::NativePointer {
                        pointee: None,
                        address_space: MemoryRegion::UnknownHeap,
                        evidence: evidence.clone(),
                    };
                }

                if inner.ends_with('*') || Self::is_known_primitive_name(inner) {
                    let pointee = Self::parse(Some(inner), Some(evidence));
                    return TypeConstraint::NativePointer {
                        pointee: Some(Box::new(pointee)),
                        address_space: MemoryRegion::UnknownHeap,
                        evidence: evidence.clone(),
                    };
                }
            }

            let cleaned_pointer = Self::clean(name);
            return TypeConstraint::ManagedReference {
                ty: Some(Self::parse_type_key(&cleaned_pointer)),
                evidence: evidence.clone(),
            };
        }

        let key = Self::parse_type_key(&Self::clean(name));
        TypeConstraint::ManagedReference {
            ty: Some(key),
            evidence: evidence.clone(),
        }
    }

    fn is_known_primitive_name(name: &str) -> bool {
        matches!(
            name,
            "bool"
                | "System.Boolean"
                | "int8_t"
                | "sbyte"
                | "System.SByte"
                | "uint8_t"
                | "byte"
                | "System.Byte"
                | "int16_t"
                | "short"
                | "System.Int16"
                | "uint16_t"
                | "ushort"
                | "System.UInt16"
                | "char"
                | "Il2CppChar"
                | "System.Char"
                | "int32_t"
                | "int"
                | "System.Int32"
                | "uint32_t"
                | "uint"
                | "System.UInt32"
                | "int64_t"
                | "long"
                | "System.Int64"
                | "uint64_t"
                | "ulong"
                | "System.UInt64"
                | "float"
                | "System.Single"
                | "double"
                | "System.Double"
                | "intptr_t"
                | "System.IntPtr"
                | "uintptr_t"
                | "System.UIntPtr"
        )
    }

    fn clean(name: &str) -> String {
        let mut trimmed = name.trim_end_matches(['*', '&']);
        let mut is_il2cpp_mangled = false;
        if let Some(stripped) = trimmed.strip_suffix("_o") {
            trimmed = stripped;
            is_il2cpp_mangled = true;
        } else if let Some(stripped) = trimmed.strip_suffix("_array") {
            trimmed = stripped;
            is_il2cpp_mangled = true;
        }

        // Only for dotless IL2CPP C++ mangled names (`UnityEngine_Transform_o`)
        // turn '_' into '.'; never Replace("_o", "") over the whole string
        // (`my_object_o` -> `mybject`), and never touch user underscores in an
        // already dotted C# name.
        if is_il2cpp_mangled && !trimmed.contains('.') {
            trimmed.replace('_', ".")
        } else {
            trimmed.to_string()
        }
    }

    fn integer(
        width: i32,
        signedness: Signedness,
        evidence: EvidenceSet,
        is_character: bool,
    ) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness,
            evidence,
            is_character,
            is_zero_literal: false,
        }
    }
}
