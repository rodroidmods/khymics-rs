//! Port of `Khymics.Decompiler/Semantics/AccessPaths/BitPieces.cs`.
//!
//! 整数寄存器里按位拼出来的值，某一段字节来自哪颗值的哪几个字节。只按位运算的语义走，不认形状：
//! 位域插入 `arm64.bfi(底, 插入值, lsb, 位数)`、`a | b`、`a << k` / `a >>u k`（k 是 8 的倍数）、
//! `a & 掩码`、`zero_extend(a)`。只认按整字节对齐的；一段字节跨了两颗来源、或说不清的，给 null。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint};

/// NOTE(port): C# `AccessPathFacts.TryInteger`；`access_path_facts.rs` 尚未 port 该静态
/// （仅 `same_type`），按 C# 原式在此镜像（只收整型 ConstValue，char 不算）。
fn try_integer(expression: &SemanticExpression) -> Option<i64> {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        khymics_core::ir::ConstValue::I64(v) => Some(*v),
        khymics_core::ir::ConstValue::U64(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::I32(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::U32(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::I16(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::U16(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::U8(v) => Some(*v as i64),
        khymics_core::ir::ConstValue::I8(v) => Some(*v as i64),
        _ => None,
    }
}

pub struct BitPieces;

impl BitPieces {
    /// `value` 从第 `within` 字节起 `width` 个字节的来源：
    /// `Source` 为 null 表示这几个字节全是零；不是按位拼装的值原样给回自己。
    pub fn locate(
        value: &Arc<SemanticExpression>,
        within: i64,
        width: i32,
    ) -> Option<(Option<Arc<SemanticExpression>>, i64)> {
        if width <= 0 || within < 0 {
            None
        } else {
            Self::walk(value, within, width, 0)
        }
    }

    fn walk(
        value: &Arc<SemanticExpression>,
        within: i64,
        width: i32,
        depth: i32,
    ) -> Option<(Option<Arc<SemanticExpression>>, i64)> {
        if depth > 16 {
            return None;
        }

        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.bfi" && arguments.len() == 4 => {
                let lsb = try_integer(&arguments[2])?;
                let bits = try_integer(&arguments[3])?;
                if !(lsb % 8 == 0 && bits % 8 == 0 && bits > 0) {
                    return Some((Some(value.clone()), within));
                }
                let begin = lsb / 8;
                let end = begin + bits / 8;
                if within >= begin && within + width as i64 <= end {
                    let inserted = Arc::new(arguments[1].clone());
                    return Self::walk(&inserted, within - begin, width, depth + 1);
                }
                if within + width as i64 <= begin || within >= end {
                    let host = Arc::new(arguments[0].clone());
                    return Self::walk(&host, within, width, depth + 1);
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" || operator.as_ref() == "^" => {
                if Self::is_zero(right, within, width, depth + 1) {
                    return Self::walk(left, within, width, depth + 1);
                }
                if Self::is_zero(left, within, width, depth + 1) {
                    return Self::walk(right, within, width, depth + 1);
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<" => {
                let Some(shift) = try_integer(right) else {
                    return Some((Some(value.clone()), within));
                };
                if !(shift % 8 == 0 && (0..64).contains(&shift)) {
                    return Some((Some(value.clone()), within));
                }
                let bytes = shift / 8;
                if within >= bytes {
                    return Self::walk(left, within - bytes, width, depth + 1);
                }
                if within + width as i64 <= bytes {
                    Some((None, 0))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == ">>u" => {
                let Some(shift) = try_integer(right) else {
                    return Some((Some(value.clone()), within));
                };
                if !(shift % 8 == 0 && (0..64).contains(&shift)) {
                    return Some((Some(value.clone()), within));
                }
                let Some(operand_bytes) = Self::byte_width(&left.ty) else {
                    return Some((Some(value.clone()), within));
                };
                let bytes = shift / 8;
                if within + bytes + width as i64 <= operand_bytes {
                    return Self::walk(left, within + bytes, width, depth + 1);
                }
                if within >= operand_bytes - bytes {
                    Some((None, 0))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "&" => {
                if let Some(kept) = Self::mask_bytes(right, within, width) {
                    let _ = left;
                    return if kept {
                        Self::walk(left, within, width, depth + 1)
                    } else {
                        Some((None, 0))
                    };
                }
                if let Some(kept) = Self::mask_bytes(left, within, width) {
                    return if kept {
                        Self::walk(right, within, width, depth + 1)
                    } else {
                        Some((None, 0))
                    };
                }
                Some((Some(value.clone()), within))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "zero_extend" || operator.as_ref() == "uint_convert" =>
            {
                let Some(narrow_bytes) = Self::byte_width(&operand.ty) else {
                    return Some((Some(value.clone()), within));
                };
                if within + width as i64 <= narrow_bytes {
                    return Self::walk(operand, within, width, depth + 1);
                }
                if within >= narrow_bytes {
                    Some((None, 0))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
                let Some(inner_bytes) = Self::byte_width(&operand.ty) else {
                    return Some((Some(value.clone()), within));
                };
                let TypeConstraint::Integer {
                    width: outer_bits, ..
                } = &value.ty
                else {
                    return Some((Some(value.clone()), within));
                };
                let signed_inner = matches!(
                    &operand.ty,
                    TypeConstraint::Integer {
                        signedness: Signedness::Signed,
                        ..
                    }
                );
                if !(*outer_bits as i64 >= inner_bytes * 8
                    && (!signed_inner || *outer_bits as i64 == inner_bytes * 8))
                {
                    return Some((Some(value.clone()), within));
                }
                if within + width as i64 <= inner_bytes {
                    return Self::walk(operand, within, width, depth + 1);
                }
                if within >= inner_bytes {
                    Some((None, 0))
                } else {
                    None
                }
            }
            _ => Some((Some(value.clone()), within)),
        }
    }

    /// 这几个字节可证为零。
    fn is_zero(value: &SemanticExpression, within: i64, width: i32, depth: i32) -> bool {
        if depth > 16 {
            return false;
        }
        if let Some(constant) = try_integer(value) {
            for index in within..within + width as i64 {
                if index < 8 && ((constant >> (index * 8)) & 0xFF) != 0 {
                    return false;
                }
            }
            return true;
        }
        // ARM64 通用寄存器写 32 位及更窄的标量（w 寄存器）硬件零扩展至 64 位。
        let is_sign_extend = matches!(
            &value.kind,
            SemanticExpressionKind::Unary { operator, .. }
                if operator.as_ref() == "sign_extend" || operator.as_ref() == "int_convert"
        );
        if !is_sign_extend
            && let Some(scalar_bytes) = Self::byte_width(&value.ty)
            && (1..=4).contains(&scalar_bytes)
            && within >= scalar_bytes
        {
            return true;
        }
        let arc = Arc::new(value.clone());
        matches!(Self::walk(&arc, within, width, depth), Some((None, _)))
    }

    /// 掩码在这几个字节上全是 0xFF（true）或全是 0x00（false）；混着的、不是常数的给 null。
    fn mask_bytes(mask: &SemanticExpression, within: i64, width: i32) -> Option<bool> {
        let bits = try_integer(mask)?;
        let mut kept: Option<bool> = None;
        for index in within..within + width as i64 {
            let piece = if index < 8 {
                (bits >> (index * 8)) & 0xFF
            } else {
                0
            };
            let here = if piece == 0xFF {
                true
            } else if piece == 0 {
                false
            } else {
                return None;
            };
            if let Some(before) = kept
                && before != here
            {
                return None;
            }
            kept = Some(here);
        }
        kept
    }

    fn byte_width(ty: &TypeConstraint) -> Option<i64> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if *width > 0 && width % 8 == 0 => {
                Some((*width / 8) as i64)
            }
            TypeConstraint::Float { width, .. } if *width == 32 || *width == 64 => {
                Some((*width / 8) as i64)
            }
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 && width % 8 == 0 => {
                    Some((*width / 8) as i64)
                }
                _ => None,
            },
            _ => None,
        }
    }
}
