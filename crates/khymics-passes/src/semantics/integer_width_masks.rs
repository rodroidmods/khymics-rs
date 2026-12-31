//! Port of `Khymics.Decompiler/Semantics/IntegerWidthMasks.cs`.
//!
//! 整宽相与是空操作。ARM64 取 `char` / `ushort` / `byte` 要靠
//! `and w8, w0, #0xffff` 一类立即数截位；值本来就是那个宽度的无符号数时，
//! 这一步什么也没改。
//!
//! 有符号数不算：符号扩展过的值被截位会真的改掉。普通 `int & 0xFFFF`
//! 也是截位，不能收。字符还要能顺着 `get_Chars` / `IsCharacter`
//! 认出来——GPR 里类型常被抬成 i32。
//!
//! NOTE(port): `Func<SemanticExpression, bool>?` maps to
//! `Option<&dyn Fn(&SemanticExpression) -> bool>`; dictionaries/sets map to
//! `&IndexMap<i32, SemanticExpression>` / `&IndexSet<i32>` (C#
//! `IReadOnlyDictionary` / `IReadOnlySet`).

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind, Signedness,
    TypeConstraint,
};

pub struct IntegerWidthMasks;

impl IntegerWidthMasks {
    pub fn try_peel(
        expression: &Arc<SemanticExpression>,
        is_character: Option<&dyn Fn(&SemanticExpression) -> bool>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let fallback = |e: &SemanticExpression| Self::is_character_access(e);
        let is_character: &dyn Fn(&SemanticExpression) -> bool = is_character.unwrap_or(&fallback);
        if let Some(left) = Self::try_masked_operand(left, right, is_character) {
            return Some(left);
        }
        Self::try_masked_operand(right, left, is_character)
    }

    pub fn is_character_access(expression: &SemanticExpression) -> bool {
        if matches!(
            &expression.ty,
            TypeConstraint::Integer {
                is_character: true,
                ..
            }
        ) {
            return true;
        }
        if let SemanticExpressionKind::Call {
            display_name,
            method,
            ..
        } = &expression.kind
        {
            return display_name.as_ref() == "get_Chars"
                || method
                    .as_ref()
                    .is_some_and(|m| m.name.as_ref() == "get_Chars");
        }
        false
    }

    pub fn is_character_like(
        expression: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        character_locals: Option<&IndexSet<i32>>,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = Self::peel_widening(&Arc::new(expression.clone()));
        loop {
            let local_id = match &current.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            };
            if Self::is_character_access(&current)
                || local_id.is_some_and(|id| character_locals.is_some_and(|set| set.contains(&id)))
            {
                return true;
            }

            let peel_pred = |candidate: &SemanticExpression| {
                Self::is_character_access(&Self::peel_widening(&Arc::new(candidate.clone())))
            };
            if let Some(peeled) = Self::try_peel(&current, Some(&peel_pred)) {
                current = Self::peel_widening(&peeled);
                continue;
            }

            let Some(id) = local_id else {
                return false;
            };
            if !seen.insert(id) {
                return false;
            }
            let Some(definition) = definitions.and_then(|d| d.get(&id)) else {
                return false;
            };
            current = Self::peel_widening(definition);
        }
    }

    pub fn peel_widening(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if Self::is_integer_widening(operator)
                        && !Self::is_sign_reinterpretation(&current) =>
                {
                    current = operand.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if arguments.len() == 1 && Self::is_integer_widening(name) => {
                    current = Arc::new(arguments[0].clone());
                }
                _ => return current,
            }
        }
    }

    fn try_masked_operand(
        operand: &Arc<SemanticExpression>,
        mask: &Arc<SemanticExpression>,
        is_character: &dyn Fn(&SemanticExpression) -> bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Constant { value: raw, .. } = &mask.kind else {
            return None;
        };
        let bits = Self::mask_value(raw)?;
        let inner = Self::peel_widening(operand);
        if is_character(&inner) && bits == 0xFFFF {
            return Some(inner);
        }
        if let TypeConstraint::Integer {
            width,
            signedness: Signedness::Unsigned,
            is_character: character,
            ..
        } = &inner.ty
            && *width > 0
            && *width < 64
            && bits == (1u64 << if *character { 16 } else { *width }).wrapping_sub(1)
        {
            return Some(inner);
        }
        // 32 位里证得出非负的量（数组 / 字符串长度、集合个数）按 64 位用：`ldr w8, [arr, #24]` 再 `uxtw`，
        // 零扩展和符号扩展是同一个数，掩码只是寄存器宽度的痕迹（`(verts.Length & 4294967295L) - 1` 就是 `verts.Length - 1`）。
        if bits == 0xFFFF_FFFF
            && matches!(&inner.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && Self::is_non_negative_count(&inner)
        {
            return Some(inner);
        }
        None
    }

    /// 长度 / 个数一类按定义就非负的 32 位量：数组的 Length 字段，Length / Count 取值器（字符串、集合）。
    pub fn is_non_negative_count(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Field { key, receiver, .. }
                if key.name.as_ref() == "Length" =>
            {
                receiver
                    .as_ref()
                    .is_some_and(|owner| ManagedArrayType::is_array(&owner.ty))
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                method,
                ..
            } => {
                receiver.is_some()
                    && arguments.is_empty()
                    && method
                        .as_ref()
                        .is_some_and(|m| matches!(m.name.as_ref(), "get_Length" | "get_Count"))
            }
            _ => false,
        }
    }

    pub fn mask_value(value: &ConstValue) -> Option<u64> {
        match value {
            ConstValue::Char(c) => Some(*c as u64),
            ConstValue::U8(n) => Some(*n as u64),
            ConstValue::U16(n) => Some(*n as u64),
            ConstValue::U32(n) => Some(*n as u64),
            ConstValue::U64(n) => Some(*n),
            ConstValue::I8(n) if *n >= 0 => Some(*n as u64),
            ConstValue::I16(n) if *n >= 0 => Some(*n as u64),
            ConstValue::I32(n) if *n >= 0 => Some(*n as u64),
            ConstValue::I64(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    fn is_integer_widening(name: &str) -> bool {
        matches!(
            name,
            "int_convert"
                | "uint_convert"
                | "cast"
                | "zero_extend"
                | "sign_extend"
                | "truncate"
                | "op_Implicit"
                | "op_Explicit"
        )
    }

    /// 同宽换有无符号的窄整数转换（`(ushort)version`：窄读的扩展方式与字段类型不一致时降层写的）不是加宽，
    /// 剥掉它，加宽时的零扩展就成了符号扩展。
    pub fn is_sign_reinterpretation(unary: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Unary { operator, operand } = &unary.kind else {
            return false;
        };
        if operator.as_ref() != "cast" {
            return false;
        }
        let TypeConstraint::Integer {
            width: tw,
            signedness: to,
            ..
        } = &unary.ty
        else {
            return false;
        };
        if !matches!(tw, 8 | 16) || *to == Signedness::Unknown {
            return false;
        }
        let TypeConstraint::Integer {
            width: sw,
            signedness: from,
            ..
        } = &operand.ty
        else {
            return false;
        };
        *from != Signedness::Unknown && sw == tw && from != to
    }
}
