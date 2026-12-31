//! Port of `Khymics.Decompiler/Analysis/Origins/CallResultRoles.cs`.
//!
//! The `IAbiLayoutClassifier` interface lives in Semantics in C# and is
//! defined in `semantics::semantic_resolvers`; re-exported here for the
//! Analysis callers that reference it through this file.

use khymics_core::ir::TypeConstraint;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

pub use super::super::super::semantics::semantic_resolvers::{
    AbiLayoutClassifier, is_two_register_aggregate,
};

/// 调用之后一颗寄存器在返回值里的角色。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResultRoleKind {
    /// 说不清：返回类型没解出，或值类型的布局事实不足。
    #[default]
    Unknown,
    /// 这颗寄存器确定不承载返回值。
    None,
    /// 返回值整颗在这颗寄存器里（标量、引用、不超过 8 字节的聚合在 x0；float / double 在 v0）。
    Whole,
    /// HFA 的第 `Index` 个元素（在 v<sub>Index</sub>），元素 `Width` 位。
    Element,
    /// 9–16 字节非 HFA 聚合的第 `Index` 个 8 字节（x0 / x1）。
    Word,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResultRole {
    pub kind: ResultRoleKind,
    pub index: i32,
    pub width: i32,
}

impl ResultRole {
    pub fn new(kind: ResultRoleKind, index: i32, width: i32) -> Self {
        Self { kind, index, width }
    }

    pub fn unknown() -> Self {
        Self::default()
    }

    pub fn none() -> Self {
        Self::new(ResultRoleKind::None, 0, 0)
    }

    /// 承载返回值的一部分（整颗 / 元素 / 第几格）。
    pub fn carries(&self) -> bool {
        matches!(
            self.kind,
            ResultRoleKind::Whole | ResultRoleKind::Element | ResultRoleKind::Word
        )
    }
}

/// AAPCS64 / AAPCS32 / x64 的返回规则。只是 ABI 的表：给返回类型和寄存器，答这颗寄存器装的是返回值的哪一部分。
pub struct CallResultRoles;

impl CallResultRoles {
    pub fn of(
        return_type: Option<&TypeConstraint>,
        register: &str,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> ResultRole {
        match khymics_frontend::disasm::call_abi::current_architecture() {
            khymics_core::model::TargetArchitecture::Arm32 => {
                Self::of_arm32(return_type, register, abi)
            }
            khymics_core::model::TargetArchitecture::X64 => {
                Self::of_x64(return_type, register, abi)
            }
            _ => Self::of_arm64(return_type, register, abi),
        }
    }

    fn of_arm64(
        return_type: Option<&TypeConstraint>,
        register: &str,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> ResultRole {
        let Some((vector, number)) = Self::register(register) else {
            return ResultRole::unknown();
        };

        // 结果寄存器只有 x0、x1（通用）和 v0–v3（FP / SIMD）：别的寄存器不管返回什么都不承载。
        if number > (if vector { 3 } else { 1 }) {
            return ResultRole::none();
        }

        match return_type {
            Some(TypeConstraint::ManagedValue { ty: type_key, .. })
                if type_key.namespace.as_ref() == "System" && type_key.name.as_ref() == "Void" =>
            {
                ResultRole::none()
            }
            Some(TypeConstraint::Float { width, .. }) => {
                if vector && number == 0 {
                    ResultRole::new(ResultRoleKind::Whole, 0, *width)
                } else {
                    ResultRole::none()
                }
            }
            Some(
                TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. },
            ) => {
                if !vector && number == 0 {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            Some(TypeConstraint::ManagedValue { .. }) => {
                let managed = return_type.unwrap();
                let Some(layout) = abi.and_then(|abi| abi.try_classify_value_type_return(managed))
                else {
                    return ResultRole::unknown();
                };
                if layout.is_homogeneous_floating_aggregate() {
                    return if vector && number < layout.homogeneous_element_count {
                        ResultRole::new(
                            ResultRoleKind::Element,
                            number,
                            if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
                                64
                            } else {
                                32
                            },
                        )
                    } else {
                        ResultRole::none()
                    };
                }

                if vector {
                    return if matches!(
                        layout.kind,
                        Aapcs64TypeKind::Float32 | Aapcs64TypeKind::Float64
                    ) && number == 0
                    {
                        ResultRole::new(
                            ResultRoleKind::Whole,
                            0,
                            if layout.kind == Aapcs64TypeKind::Float64 {
                                64
                            } else {
                                32
                            },
                        )
                    } else {
                        ResultRole::none()
                    };
                }

                if is_two_register_aggregate(Some(&layout)) {
                    return if number <= 1 {
                        ResultRole::new(ResultRoleKind::Word, number, 64)
                    } else {
                        ResultRole::none()
                    };
                }

                if number == 0
                    && layout.size <= 8
                    && !matches!(
                        layout.kind,
                        Aapcs64TypeKind::Void
                            | Aapcs64TypeKind::Float32
                            | Aapcs64TypeKind::Float64
                            | Aapcs64TypeKind::Vector128
                    )
                {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            _ => ResultRole::unknown(),
        }
    }

    fn of_arm32(
        return_type: Option<&TypeConstraint>,
        register: &str,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> ResultRole {
        let Some((vector, number)) = Self::register_arm32(register) else {
            return ResultRole::unknown();
        };
        let lower = register.trim().to_ascii_lowercase();
        let is_double_reg = vector && lower.starts_with('d');
        let is_single_reg = vector && lower.starts_with('s');
        if !Self::is_arm32_return_register(vector, number) {
            return ResultRole::none();
        }

        match return_type {
            Some(TypeConstraint::ManagedValue { ty: type_key, .. })
                if type_key.namespace.as_ref() == "System" && type_key.name.as_ref() == "Void" =>
            {
                ResultRole::none()
            }
            Some(TypeConstraint::Float { width, .. }) => {
                if *width <= 32 {
                    if is_single_reg && number == 0 {
                        ResultRole::new(ResultRoleKind::Whole, 0, *width)
                    } else {
                        ResultRole::none()
                    }
                } else if is_double_reg && number == 0 {
                    ResultRole::new(ResultRoleKind::Whole, 0, *width)
                } else {
                    ResultRole::none()
                }
            }
            Some(TypeConstraint::Integer { width: 64, .. }) => {
                if !vector && number <= 1 {
                    ResultRole::new(ResultRoleKind::Word, number, 32)
                } else {
                    ResultRole::none()
                }
            }
            Some(TypeConstraint::Enum { underlying, .. })
                if matches!(underlying.as_ref(), TypeConstraint::Integer { width: 64, .. }) =>
            {
                if !vector && number <= 1 {
                    ResultRole::new(ResultRoleKind::Word, number, 32)
                } else {
                    ResultRole::none()
                }
            }
            Some(
                TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. },
            ) => {
                if !vector && number == 0 {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            Some(TypeConstraint::ManagedValue { .. }) => {
                let managed = return_type.unwrap();
                let Some(layout) = abi.and_then(|abi| abi.try_classify_value_type_return(managed))
                else {
                    return ResultRole::unknown();
                };
                if layout.is_homogeneous_floating_aggregate() {
                    if !vector || number >= layout.homogeneous_element_count {
                        return ResultRole::none();
                    }
                    let elem_bits =
                        if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
                            64
                        } else {
                            32
                        };
                    if (elem_bits == 64 && is_double_reg) || (elem_bits == 32 && is_single_reg) {
                        return ResultRole::new(ResultRoleKind::Element, number, elem_bits);
                    }
                    return ResultRole::none();
                }

                if vector {
                    if layout.kind == Aapcs64TypeKind::Float32 && is_single_reg && number == 0 {
                        return ResultRole::new(ResultRoleKind::Whole, 0, 32);
                    }
                    if layout.kind == Aapcs64TypeKind::Float64 && is_double_reg && number == 0 {
                        return ResultRole::new(ResultRoleKind::Whole, 0, 64);
                    }
                    return ResultRole::none();
                }

                if number == 0
                    && layout.size <= 4
                    && !matches!(
                        layout.kind,
                        Aapcs64TypeKind::Void
                            | Aapcs64TypeKind::Float32
                            | Aapcs64TypeKind::Float64
                            | Aapcs64TypeKind::Vector128
                    )
                {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            _ => ResultRole::unknown(),
        }
    }

    fn of_x64(
        return_type: Option<&TypeConstraint>,
        register: &str,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> ResultRole {
        let Some((vector, number, canonical)) = Self::register_x64(register) else {
            return ResultRole::unknown();
        };
        let is_primary_int = canonical == "rax";
        let is_second_int = canonical == "rdx";
        let is_primary_float = canonical == "xmm0";
        if !(is_primary_int || is_second_int || is_primary_float || (vector && number == 0)) {
            return ResultRole::none();
        }

        match return_type {
            Some(TypeConstraint::ManagedValue { ty: type_key, .. })
                if type_key.namespace.as_ref() == "System" && type_key.name.as_ref() == "Void" =>
            {
                ResultRole::none()
            }
            Some(TypeConstraint::Float { width, .. }) => {
                if is_primary_float {
                    ResultRole::new(ResultRoleKind::Whole, 0, *width)
                } else {
                    ResultRole::none()
                }
            }
            Some(
                TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. },
            ) => {
                if is_primary_int {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            Some(TypeConstraint::ManagedValue { .. }) => {
                let managed = return_type.unwrap();
                let Some(layout) = abi.and_then(|abi| abi.try_classify_value_type_return(managed))
                else {
                    return ResultRole::unknown();
                };
                if layout.is_homogeneous_floating_aggregate() {
                    return if vector && number < layout.homogeneous_element_count {
                        ResultRole::new(
                            ResultRoleKind::Element,
                            number,
                            if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
                                64
                            } else {
                                32
                            },
                        )
                    } else {
                        ResultRole::none()
                    };
                }
                if vector {
                    return if matches!(
                        layout.kind,
                        Aapcs64TypeKind::Float32 | Aapcs64TypeKind::Float64
                    ) && is_primary_float
                    {
                        ResultRole::new(
                            ResultRoleKind::Whole,
                            0,
                            if layout.kind == Aapcs64TypeKind::Float64 {
                                64
                            } else {
                                32
                            },
                        )
                    } else {
                        ResultRole::none()
                    };
                }
                if is_two_register_aggregate(Some(&layout)) {
                    if is_primary_int {
                        return ResultRole::new(ResultRoleKind::Word, 0, 64);
                    }
                    if is_second_int {
                        return ResultRole::new(ResultRoleKind::Word, 1, 64);
                    }
                    return ResultRole::none();
                }
                if is_primary_int
                    && layout.size <= 8
                    && !matches!(
                        layout.kind,
                        Aapcs64TypeKind::Void
                            | Aapcs64TypeKind::Float32
                            | Aapcs64TypeKind::Float64
                            | Aapcs64TypeKind::Vector128
                    )
                {
                    ResultRole::new(ResultRoleKind::Whole, 0, 0)
                } else {
                    ResultRole::none()
                }
            }
            _ => ResultRole::unknown(),
        }
    }

    fn is_arm32_return_register(vector: bool, number: i32) -> bool {
        if vector {
            (0..=3).contains(&number)
        } else {
            (0..=1).contains(&number)
        }
    }

    fn register_arm32(register: &str) -> Option<(bool, i32)> {
        let text = register.trim().to_ascii_lowercase();
        if text.is_empty() {
            return None;
        }
        match text.as_str() {
            "lr" => return Some((false, 14)),
            "pc" => return Some((false, 15)),
            _ => {}
        }
        let bytes = text.as_bytes();
        if bytes.len() < 2 || !bytes[1..].iter().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let number: i32 = text[1..].parse().ok()?;
        match bytes[0] {
            b'r' => Some((false, number)),
            b's' | b'd' | b'q' => Some((true, number)),
            _ => None,
        }
    }

    fn register_x64(register: &str) -> Option<(bool, i32, String)> {
        let text = register.trim().to_ascii_lowercase();
        let canonical = match text.as_str() {
            "rax" | "eax" | "ax" | "al" | "ah" => "rax".to_string(),
            "rbx" | "ebx" | "bx" | "bl" | "bh" => "rbx".to_string(),
            "rcx" | "ecx" | "cx" | "cl" | "ch" => "rcx".to_string(),
            "rdx" | "edx" | "dx" | "dl" | "dh" => "rdx".to_string(),
            "rsi" | "esi" | "si" | "sil" => "rsi".to_string(),
            "rdi" | "edi" | "di" | "dil" => "rdi".to_string(),
            "rbp" | "ebp" | "bp" | "bpl" => "rbp".to_string(),
            "rsp" | "esp" | "sp" | "spl" => "rsp".to_string(),
            _ => {
                if let Some(rest) = text.strip_prefix('r')
                    && !rest.is_empty()
                    && rest.bytes().all(|byte| byte.is_ascii_digit())
                {
                    format!("r{rest}")
                } else if let Some(rest) = text.strip_prefix("xmm")
                    && !rest.is_empty()
                    && rest.bytes().all(|byte| byte.is_ascii_digit())
                {
                    let number: i32 = rest.parse().ok()?;
                    return Some((true, number, format!("xmm{number}")));
                } else if let Some(rest) = text.strip_prefix("ymm")
                    && !rest.is_empty()
                    && rest.bytes().all(|byte| byte.is_ascii_digit())
                {
                    let number: i32 = rest.parse().ok()?;
                    return Some((true, number, format!("xmm{number}")));
                } else {
                    return None;
                }
            }
        };
        let number = if canonical == "rax" {
            0
        } else if canonical == "rdx" {
            1
        } else {
            0
        };
        Some((false, number, canonical))
    }

    /// 寄存器名 → (是不是 FP / SIMD 寄存器, 号)：`x0` / `w0` 是通用寄存器，`v0` / `q0` / `d0` / `s0` 是 FP。
    pub fn register(register: &str) -> Option<(bool, i32)> {
        if register.len() < 2 {
            return None;
        }
        let rest = &register[1..];
        if rest.is_empty() || !rest.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let number: i32 = rest.parse().ok()?;

        match register.as_bytes()[0] {
            b'x' | b'w' | b'X' | b'W' => Some((false, number)),
            b'v' | b'q' | b'd' | b's' | b'V' | b'Q' | b'D' | b'S' => Some((true, number)),
            _ => None,
        }
    }
}
