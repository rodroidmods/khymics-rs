//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathTyping.cs`.
//!
//! 一次访存的种类 / 宽度能不能就是对某个托管槽的整颗读写。对不上的（64 位读压在两个
//! 相邻 32 位字段上、整数读 float 的位、struct 只读一段）不是字段访问，必须拒绝。

use khymics_core::ir::TypeConstraint;

use super::access_path_facts::same_type;

pub struct AccessPathTyping;

impl AccessPathTyping {
    pub fn fits(slot: &TypeConstraint, access: &TypeConstraint) -> bool {
        match slot {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                match access {
                    TypeConstraint::Unknown { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. } => true,
                    TypeConstraint::Integer { width, .. } => *width == 64,
                    _ => false,
                }
            }
            TypeConstraint::Integer { width, .. } => Self::integer_fits(*width, access),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => Self::integer_fits(*width, access),
                _ => false,
            },
            TypeConstraint::Float { width, .. } => match access {
                TypeConstraint::Unknown { .. } => true,
                TypeConstraint::Float {
                    width: accessed, ..
                } => accessed == width,
                _ => false,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => match access {
                TypeConstraint::ManagedValue { ty: accessed, .. } => {
                    same_type(Some(key), Some(accessed))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `<c>ldrb/ldrh/ldr w</c>` 的结果在寄存器里抬到 32 位，字段可以更窄；64 位访问必须正好是
    /// 64 位槽，否则可能是两个相邻字段被一次 `<c>ldr x</c>` 读出。
    fn integer_fits(width: i32, access: &TypeConstraint) -> bool {
        match access {
            TypeConstraint::Unknown { .. } => true,
            TypeConstraint::Integer {
                width: accessed, ..
            } if *accessed <= 32 => width <= 32,
            TypeConstraint::Integer {
                width: accessed, ..
            } => *accessed == width,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer {
                    width: accessed, ..
                } if *accessed <= 32 => width <= 32,
                TypeConstraint::Integer {
                    width: accessed, ..
                } => *accessed == width,
                _ => false,
            },
            _ => false,
        }
    }
}
