//! Port of `Khymics.Decompiler/Disassembly/Aapcs64Abi.cs`.

use super::aapcs64_models::{
    Aapcs64CallLayout, Aapcs64HiddenArgumentKind, Aapcs64Location, Aapcs64LocationKind,
    Aapcs64MethodSignature, Aapcs64Parameter, Aapcs64ParameterLayout, Aapcs64Type, Aapcs64TypeKind,
};

/// `sealed class Aapcs64Abi`.
pub struct Aapcs64Abi;

impl Aapcs64Abi {
    pub fn instance() -> Aapcs64Abi {
        Aapcs64Abi
    }

    pub fn classify(&self, signature: &Aapcs64MethodSignature) -> Aapcs64CallLayout {
        validate_type(&signature.return_type);

        let mut parameters: Vec<Aapcs64Parameter> = Vec::new();
        if signature.has_this {
            parameters.push(Aapcs64Parameter::with_hidden(
                "this",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::This,
            ));
        }

        parameters.extend(signature.parameters.iter().cloned());
        // Fully-shared generic return buffer is an ordinary GPR argument, before MethodInfo*.
        if signature.has_shared_generic_return {
            parameters.push(Aapcs64Parameter::with_hidden(
                "il2cppRetVal",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::SharedGenericReturn,
            ));
        }

        if signature.has_runtime_method {
            parameters.push(Aapcs64Parameter::with_hidden(
                "method",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::RuntimeMethod,
            ));
        }

        let void_type = Aapcs64Type::void();
        let return_type = if signature.has_shared_generic_return {
            &void_type
        } else {
            &signature.return_type
        };
        let return_location = self.classify_return(return_type);
        let mut structure_return: Option<Aapcs64ParameterLayout> = None;
        if return_location.kind == Aapcs64LocationKind::IndirectResult {
            structure_return = Some(Aapcs64ParameterLayout::new(
                Aapcs64Parameter::with_hidden(
                    "result",
                    Aapcs64Type::pointer(),
                    Aapcs64HiddenArgumentKind::StructureReturn,
                ),
                return_location.clone(),
            ));
        }

        let mut general_index = 0i32;
        let mut vector_index = 0i32;
        let mut stack_offset = 0i32;
        let mut layouts: Vec<Aapcs64ParameterLayout> = Vec::new();
        for parameter in &parameters {
            validate_type(&parameter.type_);
            let location = classify_parameter(
                &parameter.type_,
                &mut general_index,
                &mut vector_index,
                &mut stack_offset,
            );
            layouts.push(Aapcs64ParameterLayout::new(parameter.clone(), location));
        }

        Aapcs64CallLayout::new(
            return_location,
            layouts,
            structure_return,
            align_up(stack_offset, 16),
        )
    }

    pub fn classify_return(&self, type_: &Aapcs64Type) -> Aapcs64Location {
        validate_type(type_);
        if type_.kind == Aapcs64TypeKind::Void {
            return Aapcs64Location::void();
        }

        if type_.is_homogeneous_aggregate() {
            return registers(
                Aapcs64LocationKind::VectorRegisters,
                "v",
                0,
                type_.homogeneous_element_count,
                type_,
            );
        }

        if matches!(
            type_.kind,
            Aapcs64TypeKind::Float16
                | Aapcs64TypeKind::Float32
                | Aapcs64TypeKind::Float64
                | Aapcs64TypeKind::Vector64
                | Aapcs64TypeKind::Vector128
        ) {
            return registers(Aapcs64LocationKind::VectorRegisters, "v", 0, 1, type_);
        }

        if type_.kind == Aapcs64TypeKind::Aggregate && type_.size > 16 {
            return Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["x8".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        let register_count = 1.max(divide_round_up(type_.size, 8));
        registers(
            Aapcs64LocationKind::GeneralRegisters,
            "x",
            0,
            register_count,
            type_,
        )
    }
}

fn classify_parameter(
    type_: &Aapcs64Type,
    general_index: &mut i32,
    vector_index: &mut i32,
    stack_offset: &mut i32,
) -> Aapcs64Location {
    if type_.is_homogeneous_aggregate() {
        let count = type_.homogeneous_element_count;
        if *vector_index + count <= 8 {
            let location = registers(
                Aapcs64LocationKind::VectorRegisters,
                "v",
                *vector_index,
                count,
                type_,
            );
            *vector_index += count;
            return location;
        }

        *vector_index = 8;
        return allocate_stack(type_, false, stack_offset);
    }

    if matches!(
        type_.kind,
        Aapcs64TypeKind::Float16
            | Aapcs64TypeKind::Float32
            | Aapcs64TypeKind::Float64
            | Aapcs64TypeKind::Vector64
            | Aapcs64TypeKind::Vector128
    ) {
        if *vector_index < 8 {
            let location = registers(
                Aapcs64LocationKind::VectorRegisters,
                "v",
                *vector_index,
                1,
                type_,
            );
            *vector_index += 1;
            return location;
        }

        return allocate_stack(type_, false, stack_offset);
    }

    let indirect = type_.kind == Aapcs64TypeKind::Aggregate && type_.size > 16;
    let passed_size = if indirect { 8 } else { type_.size };
    let register_count = 1.max(divide_round_up(passed_size, 8));
    if !indirect && type_.alignment >= 16 {
        *general_index = align_up(*general_index, 2);
    }

    if *general_index + register_count <= 8 {
        let kind = if indirect {
            Aapcs64LocationKind::IndirectGeneralRegister
        } else {
            Aapcs64LocationKind::GeneralRegisters
        };
        let location = registers(kind, "x", *general_index, register_count, type_);
        *general_index += register_count;
        return location;
    }

    *general_index = 8;
    allocate_stack(type_, indirect, stack_offset)
}

fn allocate_stack(type_: &Aapcs64Type, indirect: bool, stack_offset: &mut i32) -> Aapcs64Location {
    // AAPCS64 §6.8.2 C.14: aggregates >16B passed by pointer, 8-byte aligned.
    let alignment = if indirect {
        8
    } else {
        8.max(type_.alignment.min(16))
    };
    *stack_offset = align_up(*stack_offset, alignment);
    let offset = *stack_offset;
    let stored_size = if indirect { 8 } else { type_.size.max(8) };
    *stack_offset += align_up(stored_size, 8);
    Aapcs64Location::new(
        if indirect {
            Aapcs64LocationKind::IndirectStack
        } else {
            Aapcs64LocationKind::Stack
        },
        Vec::new(),
        Some(offset),
        type_.size,
        type_.alignment,
    )
}

fn registers(
    kind: Aapcs64LocationKind,
    prefix: &str,
    start: i32,
    count: i32,
    type_: &Aapcs64Type,
) -> Aapcs64Location {
    let names = (start..start + count)
        .map(|index| format!("{prefix}{index}"))
        .collect();
    Aapcs64Location::new(kind, names, None, type_.size, type_.alignment)
}

fn validate_type(type_: &Aapcs64Type) {
    if type_.size < 0 || type_.alignment <= 0 {
        panic!("ABI 类型的大小或对齐无效。");
    }
}

fn divide_round_up(value: i32, divisor: i32) -> i32 {
    (value + divisor - 1) / divisor
}

fn align_up(value: i32, alignment: i32) -> i32 {
    (value + alignment - 1)
        .checked_div(alignment)
        .expect("alignment non-zero")
        * alignment
}
