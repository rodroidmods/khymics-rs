//! Port of `Khymics.Decompiler/Disassembly/X64/X64AbiClassifier.cs`.
//!
//! x86-64 System V (LP64) and Win64 (LLP64) call ABI classification, plus the
//! x64 slice of `TargetAbiSpec` from `Model/TargetAbi.cs` and the register
//! vocabulary from `Ir/TargetAbiDescriptor.cs`.

use khymics_core::model::{TargetAbi, TargetArchitecture};

use super::super::aapcs64_call_argument_map::Aapcs64MappedArgument;
use super::super::aapcs64_models::{
    Aapcs64CallLayout, Aapcs64HiddenArgumentKind, Aapcs64Location, Aapcs64LocationKind,
    Aapcs64MethodSignature, Aapcs64Parameter, Aapcs64ParameterLayout, Aapcs64Type,
    Aapcs64TypeKind,
};
use super::super::instruction_model::Register;
use super::register_model::{
    gpr64, rflags, xmm, SYSV_INT_ARG_NAMES, WIN64_INT_ARG_NAMES,
};

/// x64 subset of C# `TargetAbiSpec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X64AbiSpec {
    pub abi: TargetAbi,
    pub int64_alignment_bytes: i32,
    pub double_alignment_bytes: i32,
    pub int_argument_registers: Vec<String>,
    pub float_argument_registers: Vec<String>,
    pub int_return_register: String,
    pub second_int_return_register: Option<String>,
    pub float_return_register: String,
    pub indirect_return_register: Option<String>,
    pub stack_pointer_register: String,
    pub frame_pointer_register: String,
    pub stack_alignment_bytes: i32,
    pub shadow_space_bytes: i32,
    pub supports_homogeneous_float_aggregate: bool,
    pub max_direct_aggregate_return_bytes: i32,
    pub require_power_of_two_aggregate_return: bool,
    pub int_arg_base_index: i32,
    pub float_arg_base_index: i32,
}

impl X64AbiSpec {
    /// C# `TargetAbiSpec.From(TargetAbi)` for the X64 cases.
    pub fn from_abi(abi: &TargetAbi) -> Self {
        let is_win64 = abi.architecture == TargetArchitecture::X64
            && abi.calling_convention.eq_ignore_ascii_case("Win64");
        if is_win64 {
            Self {
                abi: abi.clone(),
                int64_alignment_bytes: 8,
                double_alignment_bytes: 8,
                int_argument_registers: WIN64_INT_ARG_NAMES
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
                float_argument_registers: (0..4).map(|i| format!("xmm{i}")).collect(),
                int_return_register: "rax".to_string(),
                second_int_return_register: None,
                float_return_register: "xmm0".to_string(),
                indirect_return_register: Some("rcx".to_string()),
                stack_pointer_register: "rsp".to_string(),
                frame_pointer_register: "rbp".to_string(),
                stack_alignment_bytes: 16,
                shadow_space_bytes: 32,
                supports_homogeneous_float_aggregate: false,
                max_direct_aggregate_return_bytes: 8,
                require_power_of_two_aggregate_return: true,
                int_arg_base_index: 0,
                float_arg_base_index: 4,
            }
        } else {
            Self {
                abi: abi.clone(),
                int64_alignment_bytes: 8,
                double_alignment_bytes: 8,
                int_argument_registers: SYSV_INT_ARG_NAMES
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
                float_argument_registers: (0..8).map(|i| format!("xmm{i}")).collect(),
                int_return_register: "rax".to_string(),
                second_int_return_register: Some("rdx".to_string()),
                float_return_register: "xmm0".to_string(),
                indirect_return_register: Some("rdi".to_string()),
                stack_pointer_register: "rsp".to_string(),
                frame_pointer_register: "rbp".to_string(),
                stack_alignment_bytes: 16,
                shadow_space_bytes: 0,
                supports_homogeneous_float_aggregate: false,
                max_direct_aggregate_return_bytes: 16,
                require_power_of_two_aggregate_return: false,
                int_arg_base_index: 0,
                float_arg_base_index: 6,
            }
        }
    }

    pub fn is_win64(&self) -> bool {
        self.shadow_space_bytes > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X64CallingConvention {
    SystemV,
    Win64,
}

/// Result of `X64AbiClassifier.TryMapCallArguments`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X64MappedCallArguments {
    pub receiver_input_index: Option<i32>,
    pub arguments: Vec<Aapcs64MappedArgument>,
    pub runtime_method_input_index: Option<i32>,
    pub runtime_method_stack_offset: Option<i64>,
    pub shared_generic_return_input_index: Option<i32>,
    pub shared_generic_return_stack_offset: Option<i64>,
}

/// `X64AbiClassifier`.
#[derive(Clone, Debug)]
pub struct X64Abi {
    abi: TargetAbi,
    spec: X64AbiSpec,
    convention: X64CallingConvention,
}

impl X64Abi {
    /// C# `new X64AbiClassifier(TargetAbi)`.
    pub fn new(abi: &TargetAbi) -> Self {
        let spec = X64AbiSpec::from_abi(abi);
        let convention = if spec.is_win64() {
            X64CallingConvention::Win64
        } else {
            X64CallingConvention::SystemV
        };
        Self {
            abi: abi.clone(),
            spec,
            convention,
        }
    }

    /// C# `X64AbiClassifier.For(TargetAbi)`.
    pub fn for_abi(abi: &TargetAbi) -> Self {
        Self::new(abi)
    }

    pub fn sysv() -> Self {
        Self::new(&TargetAbi::sysv_x64())
    }

    pub fn win64() -> Self {
        Self::new(&TargetAbi::win64())
    }

    pub fn convention(&self) -> X64CallingConvention {
        self.convention
    }

    pub fn abi(&self) -> &TargetAbi {
        &self.abi
    }

    pub fn abi_spec(&self) -> &X64AbiSpec {
        &self.spec
    }

    pub fn is_win64(&self) -> bool {
        self.spec.is_win64()
    }

    pub fn caller_saved_registers(&self) -> Vec<Register> {
        if self.is_win64() {
            let mut registers: Vec<Register> = vec![
                gpr64(0),
                gpr64(1),
                gpr64(2),
                gpr64(8),
                gpr64(9),
                gpr64(10),
                gpr64(11),
            ];
            registers.extend((0..6).map(xmm));
            registers.push(rflags());
            registers
        } else {
            let mut registers: Vec<Register> = vec![
                gpr64(0),
                gpr64(1),
                gpr64(2),
                gpr64(6),
                gpr64(7),
                gpr64(8),
                gpr64(9),
                gpr64(10),
                gpr64(11),
            ];
            registers.extend((0..16).map(xmm));
            registers.push(rflags());
            registers
        }
    }

    pub fn call_argument_registers(&self) -> Vec<Register> {
        if self.is_win64() {
            let mut registers: Vec<Register> = vec![gpr64(1), gpr64(2), gpr64(8), gpr64(9)];
            registers.extend((0..4).map(xmm));
            registers
        } else {
            let mut registers: Vec<Register> =
                vec![gpr64(7), gpr64(6), gpr64(2), gpr64(1), gpr64(8), gpr64(9)];
            registers.extend((0..8).map(xmm));
            registers
        }
    }

    pub fn return_candidate_registers(&self) -> Vec<Register> {
        if self.is_win64() {
            vec![gpr64(0), xmm(0)]
        } else {
            vec![gpr64(0), gpr64(2), xmm(0), xmm(1)]
        }
    }

    pub fn stack_pointer_register_name(&self) -> &'static str {
        "rsp"
    }

    pub fn frame_pointer_register_name(&self) -> &'static str {
        "rbp"
    }

    pub fn return_address_register_name(&self) -> Option<&'static str> {
        None
    }

    /// C# `Classify(Aapcs64MethodSignature)`.
    pub fn classify(&self, signature: &Aapcs64MethodSignature) -> Aapcs64CallLayout {
        validate_type(&signature.return_type);
        let return_type = if signature.has_shared_generic_return {
            Aapcs64Type::void()
        } else {
            signature.return_type.clone()
        };
        let return_location = self.classify_return(&return_type);
        if self.is_win64() {
            self.classify_win64(signature, return_location)
        } else {
            self.classify_sysv(signature, return_location)
        }
    }

    /// C# `ClassifyReturn(Aapcs64Type)`.
    pub fn classify_return(&self, type_: &Aapcs64Type) -> Aapcs64Location {
        validate_type(type_);
        if type_.kind == Aapcs64TypeKind::Void {
            return Aapcs64Location::void();
        }

        if self.is_win64() {
            if matches!(
                type_.kind,
                Aapcs64TypeKind::Float16
                    | Aapcs64TypeKind::Float32
                    | Aapcs64TypeKind::Float64
                    | Aapcs64TypeKind::Vector64
                    | Aapcs64TypeKind::Vector128
            ) {
                return Aapcs64Location::new(
                    Aapcs64LocationKind::VectorRegisters,
                    vec!["xmm0".to_string()],
                    None,
                    type_.size,
                    type_.alignment,
                );
            }

            if type_.kind == Aapcs64TypeKind::Aggregate
                && (type_.size > 8 || !is_power_of_two(type_.size.max(1)))
            {
                return Aapcs64Location::new(
                    Aapcs64LocationKind::IndirectResult,
                    vec!["rcx".to_string()],
                    None,
                    type_.size,
                    type_.alignment,
                );
            }

            return Aapcs64Location::new(
                Aapcs64LocationKind::GeneralRegisters,
                vec!["rax".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        // SysV x64
        if matches!(
            type_.kind,
            Aapcs64TypeKind::Float16
                | Aapcs64TypeKind::Float32
                | Aapcs64TypeKind::Float64
                | Aapcs64TypeKind::Vector64
                | Aapcs64TypeKind::Vector128
        ) {
            return Aapcs64Location::new(
                Aapcs64LocationKind::VectorRegisters,
                vec!["xmm0".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        if type_.is_homogeneous_floating_aggregate() {
            if type_.size <= 8 {
                return Aapcs64Location::new(
                    Aapcs64LocationKind::VectorRegisters,
                    vec!["xmm0".to_string()],
                    None,
                    type_.size,
                    type_.alignment,
                );
            }

            if type_.size <= 16 {
                return Aapcs64Location::new(
                    Aapcs64LocationKind::VectorRegisters,
                    vec!["xmm0".to_string(), "xmm1".to_string()],
                    None,
                    type_.size,
                    type_.alignment,
                );
            }

            return Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["rdi".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        if type_.kind == Aapcs64TypeKind::Aggregate && type_.size > 16 {
            return Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["rdi".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        if type_.size > 8 {
            return Aapcs64Location::new(
                Aapcs64LocationKind::GeneralRegisters,
                vec!["rax".to_string(), "rdx".to_string()],
                None,
                type_.size,
                type_.alignment,
            );
        }

        Aapcs64Location::new(
            Aapcs64LocationKind::GeneralRegisters,
            vec!["rax".to_string()],
            None,
            type_.size,
            type_.alignment,
        )
    }

    fn classify_win64(
        &self,
        signature: &Aapcs64MethodSignature,
        return_location: Aapcs64Location,
    ) -> Aapcs64CallLayout {
        let mut slot = 0usize;
        let mut stack_offset = 32i32;
        let mut structure_return: Option<Aapcs64ParameterLayout> = None;
        let mut layouts: Vec<Aapcs64ParameterLayout> = Vec::new();

        let has_sret = return_location.kind == Aapcs64LocationKind::IndirectResult;
        // Win64 C++ member functions pass `this` in rcx and `sret` in rdx;
        // static functions pass `sret` in rcx.
        if has_sret && !signature.has_this {
            let sret_loc = Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["rcx".to_string()],
                None,
                8,
                8,
            );
            structure_return = Some(Aapcs64ParameterLayout::new(
                Aapcs64Parameter::with_hidden(
                    "result",
                    Aapcs64Type::pointer(),
                    Aapcs64HiddenArgumentKind::StructureReturn,
                ),
                sret_loc,
            ));
            slot = 1;
        }

        if signature.has_this {
            let this_reg = WIN64_INT_ARG_NAMES[slot];
            slot += 1;
            layouts.push(Aapcs64ParameterLayout::new(
                Aapcs64Parameter::with_hidden(
                    "this",
                    Aapcs64Type::pointer(),
                    Aapcs64HiddenArgumentKind::This,
                ),
                Aapcs64Location::new(
                    Aapcs64LocationKind::GeneralRegisters,
                    vec![this_reg.to_string()],
                    None,
                    8,
                    8,
                ),
            ));

            if has_sret {
                let sret_reg = WIN64_INT_ARG_NAMES[slot];
                slot += 1;
                let sret_loc = Aapcs64Location::new(
                    Aapcs64LocationKind::IndirectResult,
                    vec![sret_reg.to_string()],
                    None,
                    8,
                    8,
                );
                structure_return = Some(Aapcs64ParameterLayout::new(
                    Aapcs64Parameter::with_hidden(
                        "result",
                        Aapcs64Type::pointer(),
                        Aapcs64HiddenArgumentKind::StructureReturn,
                    ),
                    sret_loc,
                ));
            }
        }

        let mut trailing: Vec<Aapcs64Parameter> = signature.parameters.clone();
        if signature.has_shared_generic_return {
            trailing.push(Aapcs64Parameter::with_hidden(
                "il2cppRetVal",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::SharedGenericReturn,
            ));
        }

        if signature.has_runtime_method {
            trailing.push(Aapcs64Parameter::with_hidden(
                "method",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::RuntimeMethod,
            ));
        }

        for param in trailing {
            validate_type(&param.type_);
            let is_float = matches!(
                param.type_.kind,
                Aapcs64TypeKind::Float16 | Aapcs64TypeKind::Float32 | Aapcs64TypeKind::Float64
            );
            let is_indirect = param.type_.kind == Aapcs64TypeKind::Aggregate
                && (param.type_.size > 8
                    || !is_power_of_two(param.type_.size.max(1)));

            let location = if slot < 4 {
                let location = if is_float {
                    Aapcs64Location::new(
                        Aapcs64LocationKind::VectorRegisters,
                        vec![format!("xmm{slot}")],
                        None,
                        param.type_.size,
                        param.type_.alignment,
                    )
                } else {
                    Aapcs64Location::new(
                        if is_indirect {
                            Aapcs64LocationKind::IndirectGeneralRegister
                        } else {
                            Aapcs64LocationKind::GeneralRegisters
                        },
                        vec![WIN64_INT_ARG_NAMES[slot].to_string()],
                        None,
                        param.type_.size,
                        param.type_.alignment,
                    )
                };
                slot += 1;
                location
            } else {
                let offset = stack_offset;
                stack_offset += 8;
                Aapcs64Location::new(
                    if is_indirect {
                        Aapcs64LocationKind::IndirectStack
                    } else {
                        Aapcs64LocationKind::Stack
                    },
                    Vec::new(),
                    Some(offset),
                    param.type_.size,
                    param.type_.alignment,
                )
            };

            layouts.push(Aapcs64ParameterLayout::new(param, location));
        }

        Aapcs64CallLayout::new(
            return_location,
            layouts,
            structure_return,
            align_up(stack_offset, 16),
        )
    }

    fn classify_sysv(
        &self,
        signature: &Aapcs64MethodSignature,
        return_location: Aapcs64Location,
    ) -> Aapcs64CallLayout {
        let mut int_idx = 0usize;
        let mut float_idx = 0usize;
        let mut stack_offset = 0i32;
        let mut structure_return: Option<Aapcs64ParameterLayout> = None;

        if return_location.kind == Aapcs64LocationKind::IndirectResult {
            let sret_loc = Aapcs64Location::new(
                Aapcs64LocationKind::IndirectResult,
                vec!["rdi".to_string()],
                None,
                8,
                8,
            );
            structure_return = Some(Aapcs64ParameterLayout::new(
                Aapcs64Parameter::with_hidden(
                    "result",
                    Aapcs64Type::pointer(),
                    Aapcs64HiddenArgumentKind::StructureReturn,
                ),
                sret_loc,
            ));
            int_idx = 1;
        }

        let mut parameters: Vec<Aapcs64Parameter> = Vec::new();
        if signature.has_this {
            parameters.push(Aapcs64Parameter::with_hidden(
                "this",
                Aapcs64Type::pointer(),
                Aapcs64HiddenArgumentKind::This,
            ));
        }

        parameters.extend(signature.parameters.iter().cloned());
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

        let mut layouts: Vec<Aapcs64ParameterLayout> = Vec::with_capacity(parameters.len());
        for param in parameters {
            validate_type(&param.type_);
            let t = &param.type_;
            let location = if matches!(
                t.kind,
                Aapcs64TypeKind::Float16
                    | Aapcs64TypeKind::Float32
                    | Aapcs64TypeKind::Float64
                    | Aapcs64TypeKind::Vector64
                    | Aapcs64TypeKind::Vector128
            ) {
                if float_idx < 8 {
                    let location = Aapcs64Location::new(
                        Aapcs64LocationKind::VectorRegisters,
                        vec![format!("xmm{float_idx}")],
                        None,
                        t.size,
                        t.alignment,
                    );
                    float_idx += 1;
                    location
                } else {
                    allocate_sysv_stack(t, &mut stack_offset)
                }
            } else if t.is_homogeneous_floating_aggregate() {
                let regs_needed: usize = if t.size <= 8 {
                    1
                } else if t.size <= 16 {
                    2
                } else {
                    0
                };
                if regs_needed > 0 && float_idx + regs_needed <= 8 {
                    let regs: Vec<String> = (float_idx..float_idx + regs_needed)
                        .map(|i| format!("xmm{i}"))
                        .collect();
                    float_idx += regs_needed;
                    Aapcs64Location::new(
                        Aapcs64LocationKind::VectorRegisters,
                        regs,
                        None,
                        t.size,
                        t.alignment,
                    )
                } else {
                    allocate_sysv_stack(t, &mut stack_offset)
                }
            } else if t.kind == Aapcs64TypeKind::Aggregate && t.size > 16 {
                // SysV x64 §3.2.3: MEMORY class passed directly on stack without consuming GPRs.
                allocate_sysv_stack(t, &mut stack_offset)
            } else {
                let eightbytes = ((t.size + 7) / 8).max(1) as usize;
                if int_idx + eightbytes <= 6 {
                    let regs: Vec<String> = (int_idx..int_idx + eightbytes)
                        .map(|i| SYSV_INT_ARG_NAMES[i].to_string())
                        .collect();
                    int_idx += eightbytes;
                    Aapcs64Location::new(
                        Aapcs64LocationKind::GeneralRegisters,
                        regs,
                        None,
                        t.size,
                        t.alignment,
                    )
                } else {
                    allocate_sysv_stack(t, &mut stack_offset)
                }
            };

            layouts.push(Aapcs64ParameterLayout::new(param, location));
        }

        Aapcs64CallLayout::new(
            return_location,
            layouts,
            structure_return,
            align_up(stack_offset, 16),
        )
    }

    /// C# `TryMapCallArguments(...)`.
    pub fn try_map_call_arguments(
        &self,
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        returns_through_shared_buffer: bool,
    ) -> Option<X64MappedCallArguments> {
        self.try_map_call_arguments_with_return(
            is_static,
            parameter_types,
            returns_through_shared_buffer,
            &Aapcs64Type::void(),
        )
    }

    /// Return-type-aware variant: aggregate returns reserve the hidden sret
    /// register on Win64 (rcx) and therefore shift receiver/arguments.
    pub fn try_map_call_arguments_with_return(
        &self,
        is_static: bool,
        parameter_types: &[Aapcs64Type],
        returns_through_shared_buffer: bool,
        return_type: &Aapcs64Type,
    ) -> Option<X64MappedCallArguments> {
        let parameters = parameter_types
            .iter()
            .enumerate()
            .map(|(index, type_)| Aapcs64Parameter::new(format!("p{index}"), type_.clone()))
            .collect();
        let signature = Aapcs64MethodSignature::full(
            return_type.clone(),
            parameters,
            !is_static,
            true,
            returns_through_shared_buffer,
        );
        let layout = self.classify(&signature);

        let mut result = X64MappedCallArguments {
            receiver_input_index: None,
            arguments: Vec::with_capacity(parameter_types.len()),
            runtime_method_input_index: None,
            runtime_method_stack_offset: None,
            shared_generic_return_input_index: None,
            shared_generic_return_stack_offset: None,
        };

        for entry in &layout.parameters {
            let loc = &entry.location;
            match entry.parameter.hidden_kind {
                Aapcs64HiddenArgumentKind::This => {
                    result.receiver_input_index = loc
                        .registers
                        .first()
                        .and_then(|name| self.try_input_index(name));
                }
                Aapcs64HiddenArgumentKind::SharedGenericReturn => {
                    if let Some(index) =
                        loc.registers.first().and_then(|name| self.try_input_index(name))
                    {
                        result.shared_generic_return_input_index = Some(index);
                    } else {
                        result.shared_generic_return_stack_offset =
                            loc.stack_offset.map(i64::from);
                    }
                }
                Aapcs64HiddenArgumentKind::RuntimeMethod => {
                    if let Some(index) =
                        loc.registers.first().and_then(|name| self.try_input_index(name))
                    {
                        result.runtime_method_input_index = Some(index);
                    } else {
                        result.runtime_method_stack_offset = loc.stack_offset.map(i64::from);
                    }
                }
                Aapcs64HiddenArgumentKind::None => {
                    let mut reg_indices: Vec<i32> = Vec::with_capacity(loc.registers.len());
                    for reg_name in &loc.registers {
                        let Some(index) = self.try_input_index(reg_name) else {
                            return None;
                        };
                        reg_indices.push(index);
                    }

                    result.arguments.push(Aapcs64MappedArgument::new(
                        loc.kind,
                        reg_indices,
                        loc.stack_offset,
                        loc.size,
                        loc.alignment,
                    ));
                }
                _ => {}
            }
        }

        Some(result)
    }

    fn try_input_index(&self, register: &str) -> Option<i32> {
        let int_list: &[&str] = if self.is_win64() {
            &WIN64_INT_ARG_NAMES
        } else {
            &SYSV_INT_ARG_NAMES
        };
        for (index, name) in int_list.iter().enumerate() {
            if name.eq_ignore_ascii_case(register) {
                return Some(self.spec.int_arg_base_index + index as i32);
            }
        }

        let float_count = self.spec.float_argument_registers.len() as i32;
        let lower = register.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("xmm") {
            if let Ok(xmm_index) = rest.parse::<i32>() {
                if xmm_index >= 0 && xmm_index < float_count {
                    return Some(self.spec.float_arg_base_index + xmm_index);
                }
            }
        }

        None
    }
}

fn allocate_sysv_stack(t: &Aapcs64Type, stack_offset: &mut i32) -> Aapcs64Location {
    let align = 8.max(t.alignment.min(16));
    *stack_offset = align_up(*stack_offset, align);
    let offset = *stack_offset;
    *stack_offset += align_up(8.max(t.size), 8);
    Aapcs64Location::new(
        Aapcs64LocationKind::Stack,
        Vec::new(),
        Some(offset),
        t.size,
        t.alignment,
    )
}

fn is_power_of_two(value: i32) -> bool {
    let value = value.max(1) as u32;
    value.is_power_of_two()
}

fn validate_type(type_: &Aapcs64Type) {
    assert!(
        type_.size >= 0 && type_.alignment > 0,
        "ABI 类型的大小或对齐无效。"
    );
}

fn align_up(value: i32, alignment: i32) -> i32 {
    let alignment = alignment.max(1);
    (value + alignment - 1) / alignment * alignment
}
