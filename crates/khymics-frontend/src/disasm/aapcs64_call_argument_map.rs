//! Port of `Khymics.Decompiler/Disassembly/Aapcs64CallArgumentMap.cs`.

use super::aapcs64_abi::Aapcs64Abi;
use super::aapcs64_models::{
    Aapcs64HiddenArgumentKind, Aapcs64LocationKind, Aapcs64MethodSignature, Aapcs64Parameter,
    Aapcs64Type,
};

/// `sealed record Aapcs64MappedArgument`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64MappedArgument {
    pub kind: Aapcs64LocationKind,
    pub input_indices: Vec<i32>,
    pub stack_offset: Option<i32>,
    pub size: i32,
    pub alignment: i32,
}

impl Aapcs64MappedArgument {
    pub fn new(
        kind: Aapcs64LocationKind,
        input_indices: Vec<i32>,
        stack_offset: Option<i32>,
        size: i32,
        alignment: i32,
    ) -> Self {
        Self {
            kind,
            input_indices,
            stack_offset,
            size,
            alignment,
        }
    }

    /// C# `IsIndirect`.
    pub fn is_indirect(&self) -> bool {
        matches!(
            self.kind,
            Aapcs64LocationKind::IndirectGeneralRegister
                | Aapcs64LocationKind::IndirectStack
                | Aapcs64LocationKind::IndirectResult
        )
    }
}

/// `static class Aapcs64CallArgumentMap`.
pub struct Aapcs64CallArgumentMap;

impl Aapcs64CallArgumentMap {
    /// sret destination pointer index in the lifting input layout.
    pub const STRUCTURE_RETURN_INPUT_INDEX: i32 = 16;
    pub const STACK_INPUT_BASE: i32 = -0x10000;
    pub const INDIRECT_STACK_INPUT_BASE: i32 = -0x4000_0000;

    pub fn try_map_user_arguments(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> (bool, Vec<i32>) {
        let signature = signature_for(is_static, parameter_types, false, false);
        let layout = Aapcs64Abi::instance().classify(&signature);
        let mut indices: Vec<i32> = Vec::new();
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }

            if parameter.location.registers.is_empty() {
                return (false, Vec::new());
            }
            match try_input_index(&parameter.location.registers[0]) {
                Some(index) => indices.push(index),
                None => return (false, Vec::new()),
            }
        }
        (true, indices)
    }

    pub fn stack_input_index(offset: i32) -> i32 {
        Self::STACK_INPUT_BASE - offset
    }

    pub fn indirect_stack_input_index(offset: i32) -> i32 {
        Self::INDIRECT_STACK_INPUT_BASE - offset
    }

    pub fn is_stack_input(index: i32) -> Option<i32> {
        if index <= Self::STACK_INPUT_BASE && index > Self::INDIRECT_STACK_INPUT_BASE {
            Some(Self::STACK_INPUT_BASE - index)
        } else {
            None
        }
    }

    pub fn is_indirect_stack_input(index: i32) -> Option<i32> {
        if index <= Self::INDIRECT_STACK_INPUT_BASE {
            Some(Self::INDIRECT_STACK_INPUT_BASE - index)
        } else {
            None
        }
    }

    pub fn is_any_stack_input(index: i32) -> Option<(i32, bool)> {
        if let Some(offset) = Self::is_indirect_stack_input(index) {
            return Some((offset, true));
        }
        if let Some(offset) = Self::is_stack_input(index) {
            return Some((offset, false));
        }
        None
    }

    pub fn try_map_user_arguments_with_stack(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> (bool, Vec<i32>) {
        let signature = signature_for(is_static, parameter_types, false, false);
        let layout = Aapcs64Abi::instance().classify(&signature);
        let mut indices: Vec<i32> = Vec::new();
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }

            if parameter.location.kind == Aapcs64LocationKind::Stack {
                if let Some(stack_offset) = parameter.location.stack_offset {
                    indices.push(Self::stack_input_index(stack_offset));
                    continue;
                }
            }

            if parameter.location.kind == Aapcs64LocationKind::IndirectStack {
                if let Some(indirect_offset) = parameter.location.stack_offset {
                    indices.push(Self::indirect_stack_input_index(indirect_offset));
                    continue;
                }
            }

            if parameter.location.registers.is_empty() {
                return (false, Vec::new());
            }
            match try_input_index(&parameter.location.registers[0]) {
                Some(index) => indices.push(index),
                None => return (false, Vec::new()),
            }
        }
        (true, indices)
    }

    pub fn try_map_user_argument_locations(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> (bool, Vec<Aapcs64MappedArgument>) {
        let signature = signature_for(is_static, parameter_types, false, false);
        let layout = Aapcs64Abi::instance().classify(&signature);
        let mut mapped: Vec<Aapcs64MappedArgument> = Vec::new();
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }

            let location = &parameter.location;
            if matches!(
                location.kind,
                Aapcs64LocationKind::Stack | Aapcs64LocationKind::IndirectStack
            ) {
                let Some(offset) = location.stack_offset else {
                    return (false, Vec::new());
                };
                mapped.push(Aapcs64MappedArgument::new(
                    location.kind,
                    Vec::new(),
                    Some(offset),
                    location.size,
                    location.alignment,
                ));
                continue;
            }

            if location.registers.is_empty() {
                return (false, Vec::new());
            }

            let mut reg_indices: Vec<i32> = Vec::with_capacity(location.registers.len());
            for reg in &location.registers {
                match try_input_index(reg) {
                    Some(idx) => reg_indices.push(idx),
                    None => return (false, Vec::new()),
                }
            }

            mapped.push(Aapcs64MappedArgument::new(
                location.kind,
                reg_indices,
                None,
                location.size,
                location.alignment,
            ));
        }
        (true, mapped)
    }

    pub fn runtime_method_input_index(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        shared_generic_return: bool,
    ) -> Option<i32> {
        let signature = signature_for(is_static, parameter_types, true, shared_generic_return);
        let layout = Aapcs64Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::RuntimeMethod {
                if parameter.location.registers.is_empty() {
                    return None;
                }
                return try_input_index(&parameter.location.registers[0]);
            }
        }
        None
    }

    pub fn runtime_method_stack_offset(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        shared_generic_return: bool,
    ) -> Option<i64> {
        let signature = signature_for(is_static, parameter_types, true, shared_generic_return);
        let layout = Aapcs64Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::RuntimeMethod {
                return if parameter.location.kind == Aapcs64LocationKind::Stack {
                    parameter.location.stack_offset.map(i64::from)
                } else {
                    None
                };
            }
        }
        None
    }

    pub fn shared_generic_return_input_index(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> Option<i32> {
        let signature = signature_for(is_static, parameter_types, true, true);
        let layout = Aapcs64Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::SharedGenericReturn {
                if parameter.location.registers.is_empty() {
                    return None;
                }
                return try_input_index(&parameter.location.registers[0]);
            }
        }
        None
    }

    pub fn shared_generic_return_stack_offset(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> Option<i64> {
        let signature = signature_for(is_static, parameter_types, true, true);
        let layout = Aapcs64Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::SharedGenericReturn {
                return if parameter.location.kind == Aapcs64LocationKind::Stack {
                    parameter.location.stack_offset.map(i64::from)
                } else {
                    None
                };
            }
        }
        None
    }

    pub fn try_input_index(register: &str) -> Option<i32> {
        if register.trim().is_empty() || register.len() < 2 {
            return None;
        }

        let first = register.as_bytes()[0] as char;
        if first == 'x' {
            if let Ok(general) = register[1..].parse::<i32>() {
                if (0..8).contains(&general) {
                    return Some(general);
                }
            }
        }

        if first == 'v' {
            if let Ok(vector) = register[1..].parse::<i32>() {
                if (0..8).contains(&vector) {
                    return Some(8 + vector);
                }
            }
        }

        None
    }
}

fn signature_for(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    has_runtime_method: bool,
    has_shared_generic_return: bool,
) -> Aapcs64MethodSignature {
    let parameters = parameter_types
        .iter()
        .enumerate()
        .map(|(index, type_)| Aapcs64Parameter::new(format!("p{index}"), type_.clone()))
        .collect();
    Aapcs64MethodSignature::full(
        Aapcs64Type::void(),
        parameters,
        !is_static,
        has_runtime_method,
        has_shared_generic_return,
    )
}

fn try_input_index(register: &str) -> Option<i32> {
    Aapcs64CallArgumentMap::try_input_index(register)
}
