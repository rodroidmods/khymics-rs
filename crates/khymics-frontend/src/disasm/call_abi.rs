//! Architecture-dispatched call ABI surface.
//!
//! The semantic passes were written against the arm64 ABI (`Aapcs64Abi` /
//! `Aapcs64CallArgumentMap`). Rather than threading a `TargetAbi` through
//! every pass signature, the session installs the target architecture once
//! per analysis thread through [`with_target_abi`] / [`TargetAbiScope`], and
//! call sites go through the dispatchers below: arm64 keeps the exact arm64
//! classification, arm32 uses [`super::aarch32::abi::Aapcs32Abi`].

use std::cell::{Cell, RefCell};

use khymics_core::model::{TargetAbi, TargetArchitecture};

use super::aapcs64_abi::Aapcs64Abi;
use super::aapcs64_call_argument_map::{Aapcs64CallArgumentMap, Aapcs64MappedArgument};
use super::aapcs64_models::{
    Aapcs64CallLayout, Aapcs64Location, Aapcs64LocationKind, Aapcs64MethodSignature, Aapcs64Type,
};
use super::aarch32::abi::Aapcs32CallArgumentMap;
use super::x64::abi::{X64Abi, X64MappedCallArguments};

thread_local! {
    static CURRENT_ARCHITECTURE: Cell<TargetArchitecture> =
        const { Cell::new(TargetArchitecture::Arm64) };
    static CURRENT_ABI: RefCell<TargetAbi> = RefCell::new(TargetAbi::aapcs64());
}

/// The architecture the current thread's analysis is targeting.
pub fn current_architecture() -> TargetArchitecture {
    CURRENT_ARCHITECTURE.with(|cell| cell.get())
}

/// Whether the current thread's analysis targets AArch32.
pub fn is_arm32() -> bool {
    current_architecture() == TargetArchitecture::Arm32
}

/// Whether the current thread's analysis targets x86-64.
pub fn is_x64() -> bool {
    current_architecture() == TargetArchitecture::X64
}

/// The target ABI the current thread's analysis is targeting.
pub fn current_abi() -> TargetAbi {
    CURRENT_ABI.with(|cell| cell.borrow().clone())
}

/// Installs the architecture for the current thread until it is changed again.
pub fn set_current_architecture(architecture: TargetArchitecture) {
    CURRENT_ARCHITECTURE.with(|cell| cell.set(architecture));
    let abi = match architecture {
        TargetArchitecture::Arm32 => TargetAbi::aapcs32(),
        TargetArchitecture::X64 => TargetAbi::sysv_x64(),
        _ => TargetAbi::aapcs64(),
    };
    CURRENT_ABI.with(|cell| *cell.borrow_mut() = abi);
}

/// Installs the exact target ABI for the current thread (including ABI variant
/// such as Windows x64 vs System V x64).
pub fn set_current_target_abi(abi: &TargetAbi) {
    CURRENT_ARCHITECTURE.with(|cell| cell.set(abi.architecture));
    CURRENT_ABI.with(|cell| *cell.borrow_mut() = abi.clone());
}

/// Restores the previous architecture when dropped.
pub struct TargetAbiScope {
    previous: TargetArchitecture,
    previous_abi: TargetAbi,
}

impl TargetAbiScope {
    pub fn enter(abi: &TargetAbi) -> Self {
        let previous = CURRENT_ARCHITECTURE.with(|cell| cell.replace(abi.architecture));
        let previous_abi =
            CURRENT_ABI.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), abi.clone()));
        Self {
            previous,
            previous_abi,
        }
    }
}

impl Drop for TargetAbiScope {
    fn drop(&mut self) {
        CURRENT_ARCHITECTURE.with(|cell| cell.set(self.previous));
        CURRENT_ABI.with(|cell| *cell.borrow_mut() = self.previous_abi.clone());
    }
}

/// Runs `body` with the target architecture taken from `abi`.
pub fn with_target_abi<R>(abi: &TargetAbi, body: impl FnOnce() -> R) -> R {
    let _scope = TargetAbiScope::enter(abi);
    body()
}

/// Classifies a method signature under the current target ABI.
pub fn classify(signature: &Aapcs64MethodSignature) -> Aapcs64CallLayout {
    if is_arm32() {
        super::aarch32::abi::Aapcs32Abi::instance().classify(signature)
    } else if is_x64() {
        x64_abi().classify(signature)
    } else {
        Aapcs64Abi::instance().classify(signature)
    }
}

/// Classifies a return type under the current target ABI.
pub fn classify_return(type_: &Aapcs64Type) -> Aapcs64Location {
    if is_arm32() {
        super::aarch32::abi::Aapcs32Abi::instance().classify_return(type_)
    } else if is_x64() {
        x64_abi().classify_return(type_)
    } else {
        Aapcs64Abi::instance().classify_return(type_)
    }
}

/// The call-input index that carries the sret destination pointer.
pub fn structure_return_input_index() -> i32 {
    if is_arm32() {
        Aapcs32CallArgumentMap::STRUCTURE_RETURN_INPUT_INDEX
    } else if is_x64() {
        let abi = x64_abi();
        abi.abi_spec()
            .indirect_return_register
            .as_deref()
            .and_then(|register| x64_try_input_index(&abi, register))
            .unwrap_or(0)
    } else {
        Aapcs64CallArgumentMap::STRUCTURE_RETURN_INPUT_INDEX
    }
}

fn x64_abi() -> X64Abi {
    X64Abi::new(&current_abi())
}

fn x64_map(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    returns_through_shared_buffer: bool,
) -> Option<X64MappedCallArguments> {
    x64_abi().try_map_call_arguments(is_static, parameter_types, returns_through_shared_buffer)
}

fn x64_map_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    returns_through_shared_buffer: bool,
    return_type: &Aapcs64Type,
) -> Option<X64MappedCallArguments> {
    x64_abi().try_map_call_arguments_with_return(
        is_static,
        parameter_types,
        returns_through_shared_buffer,
        return_type,
    )
}

fn x64_try_input_index(abi: &X64Abi, register: &str) -> Option<i32> {
    let spec = abi.abi_spec();
    let lower = register.trim().to_ascii_lowercase();
    for (index, name) in spec.int_argument_registers.iter().enumerate() {
        if name.as_str().eq_ignore_ascii_case(lower.as_str()) {
            return Some(spec.int_arg_base_index + index as i32);
        }
    }
    let float_count = spec.float_argument_registers.len() as i32;
    if let Some(rest) = lower.strip_prefix("xmm") {
        if let Ok(index) = rest.parse::<i32>() {
            if index >= 0 && index < float_count {
                return Some(spec.float_arg_base_index + index);
            }
        }
    }
    None
}

fn x64_indices(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    include_stack: bool,
) -> (bool, Vec<i32>) {
    x64_indices_with_return(is_static, parameter_types, include_stack, &Aapcs64Type::void())
}

fn x64_indices_with_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    include_stack: bool,
    return_type: &Aapcs64Type,
) -> (bool, Vec<i32>) {
    let Some(mapped) = x64_map_for_return(is_static, parameter_types, false, return_type) else {
        return (false, Vec::new());
    };
    let mut indices = Vec::new();
    for argument in &mapped.arguments {
        if let Some(index) = argument.input_indices.first() {
            indices.push(*index);
            continue;
        }
        if include_stack {
            if let Some(offset) = argument.stack_offset {
                if argument.kind == Aapcs64LocationKind::IndirectStack {
                    indices.push(indirect_stack_input_index(offset));
                } else {
                    indices.push(stack_input_index(offset));
                }
                continue;
            }
        }
        return (false, Vec::new());
    }
    (true, indices)
}

pub fn try_map_user_arguments(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
) -> (bool, Vec<i32>) {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_map_user_arguments(is_static, parameter_types)
    } else if is_x64() {
        x64_indices(is_static, parameter_types, false)
    } else {
        Aapcs64CallArgumentMap::try_map_user_arguments(is_static, parameter_types)
    }
}

pub fn try_map_user_arguments_with_stack(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
) -> (bool, Vec<i32>) {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_map_user_arguments_with_stack(is_static, parameter_types)
    } else if is_x64() {
        x64_indices(is_static, parameter_types, true)
    } else {
        Aapcs64CallArgumentMap::try_map_user_arguments_with_stack(is_static, parameter_types)
    }
}

pub fn try_map_user_argument_locations(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
) -> (bool, Vec<Aapcs64MappedArgument>) {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_map_user_argument_locations(is_static, parameter_types)
    } else if is_x64() {
        let Some(mapped) = x64_map(is_static, parameter_types, false) else {
            return (false, Vec::new());
        };
        for argument in &mapped.arguments {
            if argument.input_indices.is_empty() && argument.stack_offset.is_none() {
                return (false, Vec::new());
            }
        }
        (true, mapped.arguments)
    } else {
        Aapcs64CallArgumentMap::try_map_user_argument_locations(is_static, parameter_types)
    }
}

pub fn runtime_method_input_index(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    shared_generic_return: bool,
) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::runtime_method_input_index(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    } else if is_x64() {
        x64_map(is_static, parameter_types, shared_generic_return)
            .and_then(|mapped| mapped.runtime_method_input_index)
    } else {
        Aapcs64CallArgumentMap::runtime_method_input_index(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    }
}

pub fn runtime_method_stack_offset(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    shared_generic_return: bool,
) -> Option<i64> {
    if is_arm32() {
        Aapcs32CallArgumentMap::runtime_method_stack_offset(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    } else if is_x64() {
        x64_map(is_static, parameter_types, shared_generic_return)
            .and_then(|mapped| mapped.runtime_method_stack_offset)
    } else {
        Aapcs64CallArgumentMap::runtime_method_stack_offset(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    }
}

pub fn shared_generic_return_input_index(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::shared_generic_return_input_index(is_static, parameter_types)
    } else if is_x64() {
        x64_map(is_static, parameter_types, true)
            .and_then(|mapped| mapped.shared_generic_return_input_index)
    } else {
        Aapcs64CallArgumentMap::shared_generic_return_input_index(is_static, parameter_types)
    }
}

pub fn shared_generic_return_stack_offset(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
) -> Option<i64> {
    if is_arm32() {
        Aapcs32CallArgumentMap::shared_generic_return_stack_offset(is_static, parameter_types)
    } else if is_x64() {
        x64_map(is_static, parameter_types, true)
            .and_then(|mapped| mapped.shared_generic_return_stack_offset)
    } else {
        Aapcs64CallArgumentMap::shared_generic_return_stack_offset(is_static, parameter_types)
    }
}

pub fn stack_input_index(offset: i32) -> i32 {
    if is_arm32() {
        Aapcs32CallArgumentMap::stack_input_index(offset)
    } else {
        Aapcs64CallArgumentMap::stack_input_index(offset)
    }
}

pub fn indirect_stack_input_index(offset: i32) -> i32 {
    if is_arm32() {
        Aapcs32CallArgumentMap::indirect_stack_input_index(offset)
    } else {
        Aapcs64CallArgumentMap::indirect_stack_input_index(offset)
    }
}

pub fn is_stack_input(index: i32) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::is_stack_input(index)
    } else {
        Aapcs64CallArgumentMap::is_stack_input(index)
    }
}

pub fn is_indirect_stack_input(index: i32) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::is_indirect_stack_input(index)
    } else {
        Aapcs64CallArgumentMap::is_indirect_stack_input(index)
    }
}

pub fn is_any_stack_input(index: i32) -> Option<(i32, bool)> {
    if is_arm32() {
        Aapcs32CallArgumentMap::is_any_stack_input(index)
    } else {
        Aapcs64CallArgumentMap::is_any_stack_input(index)
    }
}

pub fn try_map_user_arguments_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    return_type: &Aapcs64Type,
) -> (bool, Vec<i32>) {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_map_user_arguments_with_return(
            is_static,
            parameter_types,
            return_type,
        )
    } else if is_x64() {
        x64_indices_with_return(is_static, parameter_types, false, return_type)
    } else {
        Aapcs64CallArgumentMap::try_map_user_arguments(is_static, parameter_types)
    }
}

pub fn try_map_user_arguments_with_stack_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    return_type: &Aapcs64Type,
) -> (bool, Vec<i32>) {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_map_user_arguments_with_stack_and_return(
            is_static,
            parameter_types,
            return_type,
        )
    } else if is_x64() {
        x64_indices_with_return(is_static, parameter_types, true, return_type)
    } else {
        Aapcs64CallArgumentMap::try_map_user_arguments_with_stack(is_static, parameter_types)
    }
}

pub fn receiver_input_index_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    return_type: &Aapcs64Type,
) -> Option<i32> {
    if is_static {
        return None;
    }
    if is_arm32() {
        Aapcs32CallArgumentMap::receiver_input_index(is_static, parameter_types, return_type)
    } else if is_x64() {
        x64_map_for_return(is_static, parameter_types, false, return_type)
            .and_then(|mapped| mapped.receiver_input_index)
    } else {
        Some(0)
    }
}

pub fn runtime_method_input_index_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    shared_generic_return: bool,
    return_type: &Aapcs64Type,
) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::runtime_method_input_index_with_return(
            is_static,
            parameter_types,
            shared_generic_return,
            return_type,
        )
    } else if is_x64() {
        x64_map_for_return(is_static, parameter_types, shared_generic_return, return_type)
            .and_then(|mapped| mapped.runtime_method_input_index)
    } else {
        Aapcs64CallArgumentMap::runtime_method_input_index(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    }
}

pub fn runtime_method_stack_offset_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    shared_generic_return: bool,
    return_type: &Aapcs64Type,
) -> Option<i64> {
    if is_arm32() {
        Aapcs32CallArgumentMap::runtime_method_stack_offset_with_return(
            is_static,
            parameter_types,
            shared_generic_return,
            return_type,
        )
    } else if is_x64() {
        x64_map_for_return(is_static, parameter_types, shared_generic_return, return_type)
            .and_then(|mapped| mapped.runtime_method_stack_offset)
    } else {
        Aapcs64CallArgumentMap::runtime_method_stack_offset(
            is_static,
            parameter_types,
            shared_generic_return,
        )
    }
}

pub fn shared_generic_return_input_index_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    return_type: &Aapcs64Type,
) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::shared_generic_return_input_index_with_return(
            is_static,
            parameter_types,
            return_type,
        )
    } else if is_x64() {
        x64_map_for_return(is_static, parameter_types, true, return_type)
            .and_then(|mapped| mapped.shared_generic_return_input_index)
    } else {
        Aapcs64CallArgumentMap::shared_generic_return_input_index(is_static, parameter_types)
    }
}

pub fn shared_generic_return_stack_offset_for_return(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    return_type: &Aapcs64Type,
) -> Option<i64> {
    if is_arm32() {
        Aapcs32CallArgumentMap::shared_generic_return_stack_offset_with_return(
            is_static,
            parameter_types,
            return_type,
        )
    } else if is_x64() {
        x64_map_for_return(is_static, parameter_types, true, return_type)
            .and_then(|mapped| mapped.shared_generic_return_stack_offset)
    } else {
        Aapcs64CallArgumentMap::shared_generic_return_stack_offset(is_static, parameter_types)
    }
}

pub fn try_input_index(register: &str) -> Option<i32> {
    if is_arm32() {
        Aapcs32CallArgumentMap::try_input_index(register)
    } else if is_x64() {
        x64_try_input_index(&x64_abi(), register)
    } else {
        Aapcs64CallArgumentMap::try_input_index(register)
    }
}
