//! Port of `Khymics.Decompiler/Semantics/IntegerWidthMaskFolding.cs`.
//!
//! 语义层剥掉整宽相与。条件码折叠只能看见当前表达式的类型；
//! `get_Chars` 的结果先进局部、类型还是 i32 时，必须顺着定义证明操作数是字符，才能把 `65535 & c` 收成 `c`。
//! 一颗不超过 4 字节的值类型在寄存器里传：转交之前 clang 用正好它那么宽的全 1 掩码清掉寄存器其余位，对这颗值本身那是空操作。
//! `x & 0xFFFF`，x 是 short / sbyte 一类有符号窄整数：只留下 x 的位型，就是 `(ushort)x`。
//! 等不等比较的两边都是同一种窄整数换了有无符号：同宽重解释是双射，等不等与原值一样，写回 `a != b`。
//! `((x << 32) + (c << 32)) >> 32`（算术右移）：低 32 位里算 `x + c` 再符号扩展到 64 位，写回 32 位的 `x + c`。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::integer_width_masks::IntegerWidthMasks;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `record IntegerWidthMaskFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct IntegerWidthMaskFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct IntegerWidthMaskFolding;

impl IntegerWidthMaskFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> IntegerWidthMaskFoldingResult {
        Self::apply_core(method, lookup)
    }

    fn apply_core(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> IntegerWidthMaskFoldingResult {
        let definitions = SemanticDefinitions::collect(&method);
        let characters = Self::character_locals(&method, &definitions);
        let characters_set: indexmap::IndexSet<i32> = characters.iter().copied().collect();
        let folded = Cell::new(0i32);
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let before = folded.get();
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite(expression, &definitions, &characters_set, lookup, &folded)
                });
                if folded.get() != before {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            IntegerWidthMaskFoldingResult { method, folded: 0 }
        } else {
            IntegerWidthMaskFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    fn character_locals(
        method: &SemanticMethod,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashSet<i32> {
        let mut assigns: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                assigns.entry(*id).or_default().push(value.clone());
            }
        }

        let mut characters: HashSet<i32> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in assigns.iter() {
                let character_set: indexmap::IndexSet<i32> = characters.iter().copied().collect();
                if characters.contains(id) {
                    continue;
                }
                characters.insert(*id);
                let all_character = values.iter().all(|value| {
                    IntegerWidthMasks::is_character_like(
                        value,
                        Some(definitions),
                        Some(&character_set),
                    )
                });
                if !all_character {
                    characters.remove(id);
                    continue;
                }
                changed = true;
            }
        }
        characters
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        characters: &indexmap::IndexSet<i32>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(word) = Self::sign_extended_word_sum(&expression) {
            folded.set(folded.get() + 1);
            return word;
        }
        if let Some(whole) = Self::whole_value_mask(&expression, lookup) {
            folded.set(folded.get() + 1);
            return whole;
        }
        if let Some(reinterpreted) = Self::signed_narrow_mask(&expression) {
            folded.set(folded.get() + 1);
            return reinterpreted;
        }
        if let Some(equality) = Self::reinterpreted_narrow_equality(&expression) {
            folded.set(folded.get() + 1);
            return equality;
        }
        let is_character = |operand: &SemanticExpression| {
            IntegerWidthMasks::is_character_like(operand, Some(definitions), Some(characters))
        };
        match IntegerWidthMasks::try_peel(&expression, Some(&is_character)) {
            Some(peeled) => {
                folded.set(folded.get() + 1);
                peeled
            }
            None => expression,
        }
    }

    /// 一颗不超过 4 字节的值类型在寄存器里传：转交之前 clang 用正好它那么宽的全 1 掩码清掉寄存器其余的位，对这颗值本身那是空操作。
    fn whole_value_mask(
        expression: &Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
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
        for (value, mask) in [(left, right), (right, left)] {
            if let TypeConstraint::ManagedValue { ty: type_key, .. } = &value.ty
                && let Some(size) = lookup.unboxed_instance_size(type_key, None)
                && matches!(size, 1 | 2 | 4)
                && SemanticConstants::try_int64(mask)
                    .is_some_and(|bits| (bits as u64) == (1u64 << (size * 8)) - 1)
            {
                return Some(value.clone());
            }
        }
        None
    }

    /// `x & 0xFFFF`，x 是 short / sbyte 一类有符号窄整数、掩码正好是它的宽度：只留下 x 的位型，就是 `(ushort)x`。
    fn signed_narrow_mask(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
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
        for (value, mask) in [(left, right), (right, left)] {
            let SemanticExpressionKind::Constant { value: raw, .. } = &mask.kind else {
                continue;
            };
            let Some(bits) = IntegerWidthMasks::mask_value(raw) else {
                continue;
            };
            if !matches!(bits, 0xFF | 0xFFFF) {
                continue;
            }
            let width = if bits == 0xFF { 8 } else { 16 };
            let mut inner = value.clone();
            loop {
                let SemanticExpressionKind::Unary {
                    operator: conv_op,
                    operand,
                } = &inner.kind
                else {
                    break;
                };
                if !matches!(
                    conv_op.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "sign_extend"
                        | "zero_extend"
                        | "truncate"
                ) {
                    break;
                }
                let (
                    TypeConstraint::Integer { width: outer, .. },
                    TypeConstraint::Integer { width: through, .. },
                ) = (&inner.ty, &operand.ty)
                else {
                    break;
                };
                if *outer < width || *through < width {
                    break;
                }
                if IntegerWidthMasks::is_sign_reinterpretation(&inner) {
                    break;
                }
                inner = operand.clone();
            }
            if !matches!(&inner.kind, SemanticExpressionKind::Constant { .. })
                && matches!(&inner.ty, TypeConstraint::Integer { width: exact, signedness: Signedness::Signed, is_character: false, .. } if *exact == width)
            {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: inner.clone(),
                    },
                    ty: TypeConstraint::Integer {
                        width,
                        signedness: Signedness::Unsigned,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: expression.evidence.clone(),
                }));
            }
        }
        None
    }

    /// 等不等比较的两边都是同一种窄整数换了有无符号：同宽重解释是双射，等不等与原值一样，写回 `a != b`。
    fn reinterpreted_narrow_equality(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let left_reinterpreted = matches!(&left.kind, SemanticExpressionKind::Unary { .. })
            && IntegerWidthMasks::is_sign_reinterpretation(left);
        let right_reinterpreted = matches!(&right.kind, SemanticExpressionKind::Unary { .. })
            && IntegerWidthMasks::is_sign_reinterpretation(right);

        if left_reinterpreted && right_reinterpreted {
            let (
                SemanticExpressionKind::Unary {
                    operand: left_op, ..
                },
                SemanticExpressionKind::Unary {
                    operand: right_op, ..
                },
            ) = (&left.kind, &right.kind)
            else {
                return None;
            };
            return (Self::same_integer(&left.ty, &right.ty)
                && Self::same_integer(&left_op.ty, &right_op.ty))
            .then(|| {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: left_op.clone(),
                        right: right_op.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            });
        }

        let (cast, other, cast_on_left) = if left_reinterpreted {
            (left.clone(), right.clone(), true)
        } else if right_reinterpreted {
            (right.clone(), left.clone(), false)
        } else {
            return None;
        };
        let SemanticExpressionKind::Constant { value: _, .. } = &other.kind else {
            return None;
        };
        let number = SemanticConstants::try_int64(&other)?;
        let SemanticExpressionKind::Unary {
            operand: cast_operand,
            ..
        } = &cast.kind
        else {
            return None;
        };
        let TypeConstraint::Integer {
            width,
            signedness: cast_sign,
            ..
        } = &cast.ty
        else {
            return None;
        };
        let TypeConstraint::Integer {
            signedness: original_sign,
            ..
        } = &cast_operand.ty
        else {
            return None;
        };
        let width = *width;
        let (low, high) = if *cast_sign == Signedness::Unsigned {
            (0i64, (1i64 << width) - 1)
        } else {
            (-(1i64 << (width - 1)), (1i64 << (width - 1)) - 1)
        };
        if number < low || number > high {
            return None;
        }
        let retyped = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(SemanticConstants::low_bits(
                    number,
                    width,
                    *original_sign == Signedness::Signed,
                )),
                written_to_register: false,
            },
            ty: cast_operand.ty.clone(),
            evidence: other.evidence.clone(),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: if cast_on_left {
                    cast_operand.clone()
                } else {
                    Arc::new(retyped.clone())
                },
                right: if cast_on_left {
                    Arc::new(retyped)
                } else {
                    cast_operand.clone()
                },
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn same_integer(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        matches!((left, right), (
            TypeConstraint::Integer { width: a_width, signedness: a_sign, is_character: a_char, .. },
            TypeConstraint::Integer { width: b_width, signedness: b_sign, is_character: b_char, .. },
        ) if a_width == b_width && a_sign == b_sign && a_char == b_char)
    }

    /// `((x << 32) + (c << 32)) >> 32`（算术右移）：低 32 位里算 `x + c` 再符号扩展到 64 位。
    /// 写回 32 位的 `x + c`（C# 里 int 加法同样按模 2^32、再隐式加宽是符号扩展，逐位相同）。x 要是 32 位以内的整数。
    fn sign_extended_word_sum(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left: sum,
            right: shift,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != ">>"
            || SemanticConstants::try_int64(shift) != Some(32)
            || !matches!(&sum.kind, SemanticExpressionKind::Binary { operator: sum_op, .. } if sum_op.as_ref() == "+")
        {
            return None;
        }
        let SemanticExpressionKind::Binary {
            left: sum_left,
            right: sum_right,
            ..
        } = &sum.kind
        else {
            unreachable!()
        };
        let is_shift32 = |expr: &Arc<SemanticExpression>| -> Option<Arc<SemanticExpression>> {
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expr.kind
            else {
                return None;
            };
            (operator.as_ref() == "<<" && SemanticConstants::try_int64(right) == Some(32))
                .then(|| left.clone())
        };
        let (shifted_word, addend) = match (is_shift32(sum_left), sum_right.kind.clone()) {
            (Some(word), SemanticExpressionKind::Constant { .. }) => (word, sum_right.clone()),
            _ => match (&sum_left.kind, is_shift32(sum_right)) {
                (SemanticExpressionKind::Constant { .. }, Some(word)) => (word, sum_left.clone()),
                _ => return None,
            },
        };
        // shifted_word 本身是 `x << 32` 里的 x（is_shift32 返回左操作数）。
        let word = &shifted_word;
        if !matches!(&word.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
            return None;
        }
        let high = SemanticConstants::try_int64(&addend)?;
        if high & 0xFFFF_FFFF != 0 {
            return None;
        }
        let int32 = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let low = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I32((high >> 32) as i32),
                written_to_register: false,
            },
            ty: int32.clone(),
            evidence: addend.evidence.clone(),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: word.clone(),
                right: Arc::new(low),
            },
            ty: int32,
            evidence: expression.evidence.clone(),
        }))
    }
}
