//! AAPCS32 ABI classification and call-argument map.
//!
//! Mirrors `aapcs64_abi.rs` / `aapcs64_call_argument_map.rs` on the shared
//! `Aapcs64*` layout models so callers can dispatch on `TargetAbi` without a
//! second layout vocabulary.
//!
//! AAPCS32 rules implemented (ARM IHI 0042, base standard):
//! - integer/pointer arguments in `r0`–`r3`, then on the stack at `[sp]`;
//! - 8-byte aligned types (int64, float64, 8-byte aligned aggregates) round
//!   the core register number up to an even register (`r0:r1`, `r2:r3`);
//! - aggregates of at most 4 words (16 bytes) are passed in core registers or
//!   on the stack, larger aggregates are passed by pointer (in a core
//!   register when one is free, else on the stack);
//! - a composite result larger than 4 bytes is returned through a caller
//!   supplied buffer whose pointer occupies `r0` (before `this`);
//! - results: `r0` (word), `r0:r1` (double word), or `r0` indirect.
//!
//! The floating-point variant is selectable:
//! - [`Aapcs32FloatAbi::SoftFp`] (the Android `armeabi-v7a` default): floats,
//!   doubles and HFAs travel in core registers / the stack like any other
//!   composite;
//! - [`Aapcs32FloatAbi::HardFp`] (AAPCS-VFP): `s0`–`s15` for single precision
//!   and HFAs of floats, `d0`–`d7` for doubles and HFAs of doubles, falling
//!   back to the stack once those registers are exhausted.
//!
//! Register names in locations use the canonical arm32 vocabulary of
//! `aarch32::operands`: `x0`–`x3` for `r0`–`r3`, `vN` for the VFP bank.

use super::super::aapcs64_models::{
    Aapcs64CallLayout, Aapcs64HiddenArgumentKind, Aapcs64Location, Aapcs64LocationKind,
    Aapcs64MethodSignature, Aapcs64Parameter, Aapcs64ParameterLayout, Aapcs64Type, Aapcs64TypeKind,
};

/// The floating-point variant of AAPCS32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aapcs32FloatAbi {
    /// Base standard: floating-point values travel in core registers / stack.
    SoftFp,
    /// AAPCS-VFP variant: `s0`–`s15` / `d0`–`d7` carry floating-point values.
    HardFp,
}

/// AAPCS32 classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aapcs32Abi {
    float_abi: Aapcs32FloatAbi,
}

impl Default for Aapcs32Abi {
    fn default() -> Self {
        Self::instance()
    }
}

struct RegisterState {
    float_abi: Aapcs32FloatAbi,
    core: i32,
    single: i32,
    double: i32,
    stack: i32,
}

impl Aapcs32Abi {
    /// The default (Android `armeabi-v7a`) variant: base standard, softfp.
    pub fn instance() -> Aapcs32Abi {
        Aapcs32Abi {
            float_abi: Aapcs32FloatAbi::SoftFp,
        }
    }

    pub fn with_float_abi(float_abi: Aapcs32FloatAbi) -> Aapcs32Abi {
        Aapcs32Abi { float_abi }
    }

    pub fn float_abi(&self) -> Aapcs32FloatAbi {
        self.float_abi
    }

    pub fn classify(&self, signature: &Aapcs64MethodSignature) -> Aapcs64CallLayout {
        validate_type(&signature.return_type);

        let mut parameters: Vec<Aapcs64Parameter> = Vec::new();
        if signature.has_this {
            parameters.push(Aapcs64Parameter::with_hidden(
                "this",
                pointer32(),
                Aapcs64HiddenArgumentKind::This,
            ));
        }
        parameters.extend(signature.parameters.iter().map(|parameter| Aapcs64Parameter {
            name: parameter.name.clone(),
            type_: normalize_type(&parameter.type_),
            hidden_kind: parameter.hidden_kind,
        }));
        if signature.has_shared_generic_return {
            parameters.push(Aapcs64Parameter::with_hidden(
                "il2cppRetVal",
                pointer32(),
                Aapcs64HiddenArgumentKind::SharedGenericReturn,
            ));
        }
        if signature.has_runtime_method {
            parameters.push(Aapcs64Parameter::with_hidden(
                "method",
                pointer32(),
                Aapcs64HiddenArgumentKind::RuntimeMethod,
            ));
        }

        let void_type = Aapcs64Type::void();
        let return_type = if signature.has_shared_generic_return {
            &void_type
        } else {
            &signature.return_type
        };
        let return_type = normalize_type(return_type);
        let return_location = self.classify_return(&return_type);
        let indirect = return_location.kind == Aapcs64LocationKind::IndirectResult;
        let structure_return = if indirect {
            Some(Aapcs64ParameterLayout::new(
                Aapcs64Parameter::with_hidden(
                    "result",
                    pointer32(),
                    Aapcs64HiddenArgumentKind::StructureReturn,
                ),
                return_location.clone(),
            ))
        } else {
            None
        };

        let mut state = RegisterState {
            float_abi: self.float_abi,
            // The indirect result pointer occupies r0 before every other
            // argument (AAPCS32 §5.4 rule A.4).
            core: if indirect { 1 } else { 0 },
            single: 0,
            double: 0,
            stack: 0,
        };
        let mut layouts: Vec<Aapcs64ParameterLayout> = Vec::new();
        for parameter in &parameters {
            validate_type(&parameter.type_);
            let location = self.classify_parameter(&parameter.type_, &mut state);
            layouts.push(Aapcs64ParameterLayout::new(parameter.clone(), location));
        }

        Aapcs64CallLayout::new(
            return_location,
            layouts,
            structure_return,
            align_up(state.stack, 8),
        )
    }

    pub fn classify_return(&self, type_: &Aapcs64Type) -> Aapcs64Location {
        validate_type(type_);
        let normalized = normalize_type(type_);
        let type_ = &normalized;
        if type_.kind == Aapcs64TypeKind::Void {
            return Aapcs64Location::void();
        }

        if self.float_abi == Aapcs32FloatAbi::HardFp {
            if type_.is_homogeneous_aggregate() {
                return vfp_return_location(type_);
            }
            match type_.kind {
                Aapcs64TypeKind::Float16 | Aapcs64TypeKind::Float32 => {
                    return vector_location(vec!["v0".to_string()], type_);
                }
                Aapcs64TypeKind::Float64 | Aapcs64TypeKind::Vector64 => {
                    return vector_location(vec!["v0".to_string()], type_);
                }
                _ => {}
            }
        }

        // Base standard: a composite result larger than 4 bytes is returned
        // through a caller-supplied buffer whose pointer arrives in r0.
        let words = 1.max(divide_round_up(type_.size.max(1), 4));
        if words > 4 || (type_.kind == Aapcs64TypeKind::Aggregate && type_.size > 4) {
            return Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["x0".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }
        registers(Aapcs64LocationKind::GeneralRegisters, "x", 0, words, type_)
    }

    fn classify_parameter(&self, type_: &Aapcs64Type, state: &mut RegisterState) -> Aapcs64Location {
        if state.float_abi == Aapcs32FloatAbi::HardFp {
            if let Some(location) = classify_vfp_parameter(type_, state) {
                return location;
            }
        }
        classify_core_parameter(type_, state)
    }
}

fn vfp_return_location(type_: &Aapcs64Type) -> Aapcs64Location {
    let count = type_.homogeneous_element_count.max(1);
    match type_.homogeneous_element_kind {
        Some(Aapcs64TypeKind::Float64) => {
            let names = (0..count).map(|index| format!("v{index}")).collect();
            vector_location(names, type_)
        }
        _ => {
            let names = (0..count).map(|index| format!("v{index}")).collect();
            vector_location(names, type_)
        }
    }
}

/// VFP-register classification for the hardfp variant. `None` means the
/// argument does not use the VFP register bank and must go through the core
/// register / stack path.
fn classify_vfp_parameter(type_: &Aapcs64Type, state: &mut RegisterState) -> Option<Aapcs64Location> {
    if type_.is_homogeneous_aggregate() {
        let count = type_.homogeneous_element_count;
        match type_.homogeneous_element_kind {
            Some(Aapcs64TypeKind::Float64) => {
                if state.double + count <= 8 {
                    let names = (state.double..state.double + count)
                        .map(|index| format!("v{index}"))
                        .collect();
                    state.double += count;
                    return Some(vector_location(names, type_));
                }
                state.double = 8;
                return Some(allocate_stack(type_, state));
            }
            _ => {
                if state.single + count <= 16 {
                    let names = (state.single..state.single + count)
                        .map(|index| format!("v{index}"))
                        .collect();
                    state.single += count;
                    return Some(vector_location(names, type_));
                }
                state.single = 16;
                return Some(allocate_stack(type_, state));
            }
        }
    }

    match type_.kind {
        Aapcs64TypeKind::Float16 | Aapcs64TypeKind::Float32 => {
            if state.single < 16 {
                let name = format!("v{}", state.single);
                state.single += 1;
                return Some(vector_location(vec![name], type_));
            }
            state.single = 16;
            Some(allocate_stack(type_, state))
        }
        Aapcs64TypeKind::Float64 | Aapcs64TypeKind::Vector64 => {
            if state.double < 8 {
                let name = format!("v{}", state.double);
                state.double += 1;
                return Some(vector_location(vec![name], type_));
            }
            state.double = 8;
            Some(allocate_stack(type_, state))
        }
        // 128-bit vectors are passed in core registers (or the stack).
        _ => None,
    }
}

fn classify_core_parameter(type_: &Aapcs64Type, state: &mut RegisterState) -> Aapcs64Location {
    let size = type_.size.max(1);
    let words = 1.max(divide_round_up(size, 4));
    if type_.alignment >= 8 {
        state.core = align_up(state.core, 2);
    }
    if type_.kind == Aapcs64TypeKind::Aggregate {
        // AAPCS32 composite arguments are passed by value: the leading words
        // that fit in the remaining core registers go there, the rest follows
        // on the stack (contiguous in memory order).
        let fit = (4 - state.core).max(0).min(words);
        if fit <= 0 {
            state.core = 4;
            return allocate_stack(type_, state);
        }
        let location = registers(
            Aapcs64LocationKind::GeneralRegisters,
            "x",
            state.core,
            fit,
            type_,
        );
        state.core += fit;
        if fit < words {
            let stack_alignment = 4.max(type_.alignment.min(8));
            state.stack = align_up(state.stack, stack_alignment);
            let offset = state.stack;
            state.stack += (words - fit) * 4;
            return Aapcs64Location::new(
                Aapcs64LocationKind::GeneralRegisters,
                location.registers,
                Some(offset),
                type_.size,
                type_.alignment,
            );
        }
        return location;
    }
    if state.core + words <= 4 {
        let location = registers(
            Aapcs64LocationKind::GeneralRegisters,
            "x",
            state.core,
            words,
            type_,
        );
        state.core += words;
        return location;
    }
    state.core = 4;
    allocate_stack(type_, state)
}

fn allocate_stack(type_: &Aapcs64Type, state: &mut RegisterState) -> Aapcs64Location {
    let alignment = 4.max(type_.alignment.min(8));
    state.stack = align_up(state.stack, alignment);
    let offset = state.stack;
    let stored_size = align_up(type_.size.max(1), 4);
    state.stack += stored_size;
    Aapcs64Location::new(
        Aapcs64LocationKind::Stack,
        Vec::new(),
        Some(offset),
        type_.size,
        type_.alignment,
    )
}

fn allocate_indirect_stack(type_: &Aapcs64Type, state: &mut RegisterState) -> Aapcs64Location {
    state.stack = align_up(state.stack, 4);
    let offset = state.stack;
    state.stack += 4;
    Aapcs64Location::new(
        Aapcs64LocationKind::IndirectStack,
        Vec::new(),
        Some(offset),
        type_.size,
        type_.alignment,
    )
}

fn vector_location(names: Vec<String>, type_: &Aapcs64Type) -> Aapcs64Location {
    Aapcs64Location::new(
        Aapcs64LocationKind::VectorRegisters,
        names,
        None,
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

/// arm32 pointers are 4 bytes wide; the shared arm64 model builds 8-byte
/// pointers, so every pointer that enters the classifier is narrowed here.
fn pointer32() -> Aapcs64Type {
    Aapcs64Type::new(Aapcs64TypeKind::Pointer, 4, 4)
}

fn normalize_type(type_: &Aapcs64Type) -> Aapcs64Type {
    if type_.kind == Aapcs64TypeKind::Pointer {
        pointer32()
    } else {
        type_.clone()
    }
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

/// `Aapcs32MappedArgument` — same shape as the arm64 mapped argument.
pub type Aapcs32MappedArgument = super::super::aapcs64_call_argument_map::Aapcs64MappedArgument;

/// AAPCS32 call-argument map.
pub struct Aapcs32CallArgumentMap;

impl Aapcs32CallArgumentMap {
    /// The sret destination pointer is `r0`, the first call input.
    pub const STRUCTURE_RETURN_INPUT_INDEX: i32 = 0;
    pub const STACK_INPUT_BASE: i32 = -0x10000;
    pub const INDIRECT_STACK_INPUT_BASE: i32 = -0x4000_0000;

    pub fn try_map_user_arguments(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> (bool, Vec<i32>) {
        Self::try_map_user_arguments_with_return(is_static, parameter_types, &Aapcs64Type::void())
    }

    /// AAPCS32 的隐藏 sret 指针占 `r0`，返回类型决定 `this`/形参从哪个寄存器开始。
    pub fn try_map_user_arguments_with_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        return_type: &Aapcs64Type,
    ) -> (bool, Vec<i32>) {
        let signature = signature_for(is_static, parameter_types, false, false, return_type);
        let layout = Aapcs32Abi::instance().classify(&signature);
        let mut indices: Vec<i32> = Vec::new();
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }
            if parameter.location.registers.is_empty() {
                return (false, Vec::new());
            }
            match Self::try_input_index(&parameter.location.registers[0]) {
                Some(index) => indices.push(index),
                None => return (false, Vec::new()),
            }
        }
        (true, indices)
    }

    pub fn receiver_input_index(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        return_type: &Aapcs64Type,
    ) -> Option<i32> {
        if is_static {
            return None;
        }
        let signature = signature_for(is_static, parameter_types, false, false, return_type);
        let layout = Aapcs32Abi::instance().classify(&signature);
        layout
            .parameters
            .iter()
            .find(|parameter| {
                parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::This
            })
            .and_then(|parameter| parameter.location.registers.first())
            .and_then(|register| Self::try_input_index(register))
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
        Self::try_map_user_arguments_with_stack_and_return(
            is_static,
            parameter_types,
            &Aapcs64Type::void(),
        )
    }

    pub fn try_map_user_arguments_with_stack_and_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        return_type: &Aapcs64Type,
    ) -> (bool, Vec<i32>) {
        let signature = signature_for(is_static, parameter_types, false, false, return_type);
        let layout = Aapcs32Abi::instance().classify(&signature);
        let mut indices: Vec<i32> = Vec::new();
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                continue;
            }
            match parameter.location.kind {
                Aapcs64LocationKind::Stack => {
                    if let Some(stack_offset) = parameter.location.stack_offset {
                        indices.push(Self::stack_input_index(stack_offset));
                        continue;
                    }
                }
                Aapcs64LocationKind::IndirectStack => {
                    if let Some(indirect_offset) = parameter.location.stack_offset {
                        indices.push(Self::indirect_stack_input_index(indirect_offset));
                        continue;
                    }
                }
                _ => {}
            }
            if parameter.location.registers.is_empty() {
                return (false, Vec::new());
            }
            match Self::try_input_index(&parameter.location.registers[0]) {
                Some(index) => indices.push(index),
                None => return (false, Vec::new()),
            }
        }
        (true, indices)
    }

    pub fn try_map_user_argument_locations(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> (bool, Vec<Aapcs32MappedArgument>) {
        let signature = signature_for(
            is_static,
            parameter_types,
            false,
            false,
            &Aapcs64Type::void(),
        );
        let layout = Aapcs32Abi::instance().classify(&signature);
        let mut mapped: Vec<Aapcs32MappedArgument> = Vec::new();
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
                mapped.push(Aapcs32MappedArgument::new(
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
                match Self::try_input_index(reg) {
                    Some(idx) => reg_indices.push(idx),
                    None => return (false, Vec::new()),
                }
            }
            mapped.push(Aapcs32MappedArgument::new(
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
        Self::runtime_method_input_index_with_return(
            is_static,
            parameter_types,
            shared_generic_return,
            &Aapcs64Type::void(),
        )
    }

    pub fn runtime_method_input_index_with_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        shared_generic_return: bool,
        return_type: &Aapcs64Type,
    ) -> Option<i32> {
        let signature = signature_for(
            is_static,
            parameter_types,
            true,
            shared_generic_return,
            return_type,
        );
        let layout = Aapcs32Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::RuntimeMethod {
                if parameter.location.registers.is_empty() {
                    return None;
                }
                return Self::try_input_index(&parameter.location.registers[0]);
            }
        }
        None
    }

    pub fn runtime_method_stack_offset(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        shared_generic_return: bool,
    ) -> Option<i64> {
        Self::runtime_method_stack_offset_with_return(
            is_static,
            parameter_types,
            shared_generic_return,
            &Aapcs64Type::void(),
        )
    }

    pub fn runtime_method_stack_offset_with_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        shared_generic_return: bool,
        return_type: &Aapcs64Type,
    ) -> Option<i64> {
        let signature = signature_for(
            is_static,
            parameter_types,
            true,
            shared_generic_return,
            return_type,
        );
        let layout = Aapcs32Abi::instance().classify(&signature);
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
        Self::shared_generic_return_input_index_with_return(
            is_static,
            parameter_types,
            &Aapcs64Type::void(),
        )
    }

    pub fn shared_generic_return_input_index_with_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        return_type: &Aapcs64Type,
    ) -> Option<i32> {
        let signature = signature_for(is_static, parameter_types, true, true, return_type);
        let layout = Aapcs32Abi::instance().classify(&signature);
        for parameter in &layout.parameters {
            if parameter.parameter.hidden_kind == Aapcs64HiddenArgumentKind::SharedGenericReturn {
                if parameter.location.registers.is_empty() {
                    return None;
                }
                return Self::try_input_index(&parameter.location.registers[0]);
            }
        }
        None
    }

    pub fn shared_generic_return_stack_offset(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
    ) -> Option<i64> {
        Self::shared_generic_return_stack_offset_with_return(
            is_static,
            parameter_types,
            &Aapcs64Type::void(),
        )
    }

    pub fn shared_generic_return_stack_offset_with_return(
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        return_type: &Aapcs64Type,
    ) -> Option<i64> {
        let signature = signature_for(is_static, parameter_types, true, true, return_type);
        let layout = Aapcs32Abi::instance().classify(&signature);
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

    /// Map a canonical register name onto a call input index. Call inputs are
    /// `x0`–`x3` (0..3) followed by `v0`–`v7` (4..11), matching
    /// `aarch32::lift::read_call_arguments`.
    pub fn try_input_index(register: &str) -> Option<i32> {
        let register = register.trim().to_ascii_lowercase();
        if register.len() < 2 {
            return None;
        }
        let first = register.as_bytes()[0] as char;
        let number: i32 = register[1..].parse().ok()?;
        match first {
            'x' | 'r' if (0..4).contains(&number) => Some(number),
            'v' if (0..8).contains(&number) => Some(4 + number),
            's' if (0..16).contains(&number) => Some(4 + number / 2),
            'd' if (0..8).contains(&number) => Some(4 + number),
            _ => None,
        }
    }
}

fn signature_for(
    is_static: bool,
    parameter_types: &[Aapcs64Type],
    has_runtime_method: bool,
    has_shared_generic_return: bool,
    return_type: &Aapcs64Type,
) -> Aapcs64MethodSignature {
    let parameters = parameter_types
        .iter()
        .enumerate()
        .map(|(index, type_)| Aapcs64Parameter::new(format!("p{index}"), type_.clone()))
        .collect();
    Aapcs64MethodSignature::full(
        return_type.clone(),
        parameters,
        !is_static,
        has_runtime_method,
        has_shared_generic_return,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int() -> Aapcs64Type {
        Aapcs64Type::int32()
    }

    #[test]
    fn integers_go_to_r0_to_r3_then_stack() {
        let abi = Aapcs32Abi::instance();
        let layout = abi.classify(&Aapcs64MethodSignature::new(
            Aapcs64Type::int32(),
            (0..6)
                .map(|index| Aapcs64Parameter::new(format!("p{index}"), int()))
                .collect(),
        ));
        assert_eq!(layout.parameters[0].location.registers, vec!["x0"]);
        assert_eq!(layout.parameters[3].location.registers, vec!["x3"]);
        assert_eq!(layout.parameters[4].location.kind, Aapcs64LocationKind::Stack);
        assert_eq!(layout.parameters[4].location.stack_offset, Some(0));
        assert_eq!(layout.parameters[5].location.stack_offset, Some(4));
        assert_eq!(layout.return_location.registers, vec!["x0"]);
    }

    #[test]
    fn int64_rounds_core_register_to_even() {
        let abi = Aapcs32Abi::instance();
        let layout = abi.classify(&Aapcs64MethodSignature::new(
            Aapcs64Type::void(),
            vec![
                Aapcs64Parameter::new("a", int()),
                Aapcs64Parameter::new("b", Aapcs64Type::int64()),
            ],
        ));
        assert_eq!(layout.parameters[0].location.registers, vec!["x0"]);
        assert_eq!(layout.parameters[1].location.registers, vec!["x2", "x3"]);
    }

    #[test]
    fn struct_over_four_bytes_is_returned_indirectly_in_r0() {
        let abi = Aapcs32Abi::instance();
        let layout = abi.classify(&Aapcs64MethodSignature::full(
            Aapcs64Type::aggregate(8, 4),
            vec![Aapcs64Parameter::new("p", int())],
            true,
            false,
            false,
        ));
        assert_eq!(layout.return_location.kind, Aapcs64LocationKind::IndirectResult);
        assert_eq!(layout.return_location.registers, vec!["x0"]);
        assert!(layout.structure_return.is_some());
        assert_eq!(layout.parameters[0].location.registers, vec!["x1"]);
        assert_eq!(layout.parameters[1].location.registers, vec!["x2"]);
    }

    #[test]
    fn softfp_float64_uses_core_pair_and_float32_uses_one_core_register() {
        let abi = Aapcs32Abi::instance();
        let layout = abi.classify(&Aapcs64MethodSignature::new(
            Aapcs64Type::void(),
            vec![
                Aapcs64Parameter::new("a", Aapcs64Type::float32()),
                Aapcs64Parameter::new("b", Aapcs64Type::float64()),
            ],
        ));
        assert_eq!(layout.parameters[0].location.registers, vec!["x0"]);
        assert_eq!(layout.parameters[1].location.registers, vec!["x2", "x3"]);
    }

    #[test]
    fn hardfp_float64_uses_d_register() {
        let abi = Aapcs32Abi::with_float_abi(Aapcs32FloatAbi::HardFp);
        let layout = abi.classify(&Aapcs64MethodSignature::new(
            Aapcs64Type::void(),
            vec![Aapcs64Parameter::new("b", Aapcs64Type::float64())],
        ));
        assert_eq!(
            layout.parameters[0].location.kind,
            Aapcs64LocationKind::VectorRegisters
        );
        assert_eq!(layout.parameters[0].location.registers, vec!["v0"]);
    }

    #[test]
    fn argument_map_matches_call_input_layout() {
        let (ok, indices) =
            Aapcs32CallArgumentMap::try_map_user_arguments(true, &[int(), int(), int()]);
        assert!(ok);
        assert_eq!(indices, vec![0, 1, 2]);
        assert_eq!(
            Aapcs32CallArgumentMap::try_map_user_arguments(true, &[int(), int(), int(), int()]),
            (true, vec![0, 1, 2, 3])
        );
        // An instance method's `this` occupies r0 before the first argument.
        assert_eq!(
            Aapcs32CallArgumentMap::try_map_user_arguments(false, &[int(), int(), int()]),
            (true, vec![1, 2, 3])
        );
        assert_eq!(
            Aapcs32CallArgumentMap::try_map_user_arguments(
                true,
                &[int(), int(), int(), int(), int()]
            ),
            (false, Vec::new())
        );
        assert_eq!(Aapcs32CallArgumentMap::try_input_index("x0"), Some(0));
        assert_eq!(Aapcs32CallArgumentMap::try_input_index("v3"), Some(7));
        assert_eq!(Aapcs32CallArgumentMap::try_input_index("s4"), Some(6));
        assert_eq!(Aapcs32CallArgumentMap::try_input_index("d1"), Some(5));
        assert_eq!(Aapcs32CallArgumentMap::try_input_index("x9"), None);
    }

    #[test]
    fn stack_arguments_are_word_aligned() {
        let (ok, indices) = Aapcs32CallArgumentMap::try_map_user_arguments_with_stack(
            true,
            &[int(), int(), int(), int(), int()],
        );
        assert!(ok);
        assert_eq!(indices[4], Aapcs32CallArgumentMap::stack_input_index(0));
    }
}
