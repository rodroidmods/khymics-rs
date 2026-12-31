//! Port of `Khymics.Decompiler/Structuring/StructuredLinearCombinationPass.cs` (194 lines):
//! 强度削减的整数乘法写回乘法：同一个值在一条加减 / 移位 / 乘常数的式子里出现多次时，按线性组合合并它的系数——
//! `num3 + (num3 << 1) << 1` 是 `num3 * 6`（TrackTerrain 的 `new int[n * 6]`），
//! `v - h + (h << 5)` 是 `h * 31 + v`（散列的 `hash * 31 + value`），`(n << 3) - n` 是 `n * 7`。
//! clang 在 ARM64 上把乘小常数编成移位加减（`add x, x, x, lsl #k`、`sub x, x, x, lsl #k`）；语义层只认得
//! 同一句里的 `x + (x << k)`，各段分在几个临时量里、结构化内联之后才拼成一条式子的认不出。
//!
//! 整条式子按 2^w 取模（C# 默认 unchecked，w 是式子的整数宽度），移位 / 乘常数 / 加减都是这个环上的线性运算，
//! 合并前后逐位相同。只合并纯读的原子（局部、形参、它们的数值转换）：合并后它只求值一次，原来求值几次都是同一个值。
//! 所有运算节点的宽度都与整条式子相同（混宽的扩展 / 截断不是这个环上的运算），否则不动。改写自底向上做，
//! 内层先合成的 `x * 3` 到外层还会接着合（`(x * 3) << 1` → `x * 6`）；重写后运算比原来少才改
//! （`a + (b << 2)` 写成 `a + b * 4` 不省什么，源码写成哪样都可能，不动）。合并出来的那项放在最前
//! （源码的 `hash * 31 + value`）只在各项都没有副作用时做，否则保持原来的求值次序。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, TypeConstraint,
};

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::flow_equivalence::StructuralEquality;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredLinearCombinationPass : IStructuredResugaringPass`。
pub struct StructuredLinearCombinationPass;

impl Default for StructuredLinearCombinationPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredLinearCombinationPass {
    pub fn new() -> Self {
        Self
    }

    /// C# `Combine`（internal static）。
    pub fn combine(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let (operator, width) = match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+" | "-" | "<<" | "*") =>
            {
                match &expression.ty {
                    TypeConstraint::Integer { width, .. } if *width == 32 || *width == 64 => {
                        (operator.clone(), *width)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        let _ = operator;

        let mut terms: Vec<Term> = Vec::new();
        let mut constant: i64 = 0;
        let mut operators: i32 = 0;
        if !Self::collect(
            expression,
            1,
            width,
            &mut terms,
            &mut constant,
            &mut operators,
        ) || terms
            .iter()
            .any(|term| term.occurrences > 1 && !Self::is_pure_atom(&term.atom))
        {
            return None;
        }

        let reorder = !terms.iter().any(|term| Self::has_effects(&term.atom));
        let mut kept: Vec<(usize, i64)> = terms
            .iter()
            .enumerate()
            .map(|(index, term)| (index, Self::wrap(term.coefficient, width)))
            .filter(|(_, value)| *value != 0)
            .collect();
        // OrderByDescending(reorder && Occurrences > 1).ThenBy(Order)：稳定排序保持并列项原序。
        kept.sort_by(|a, b| {
            let a_key = reorder && terms[a.0].occurrences > 1;
            let b_key = reorder && terms[b.0].occurrences > 1;
            b_key
                .cmp(&a_key)
                .then_with(|| terms[a.0].order.cmp(&terms[b.0].order))
        });
        constant = Self::wrap(constant, width);
        if kept.is_empty() {
            return if terms.iter().any(|term| Self::has_effects(&term.atom)) {
                None
            } else {
                Some(Self::literal(constant, &expression.ty, expression))
            };
        }

        // 第一项取正系数的那个，免得写出一元负号开头（有副作用时不挪）。
        if let Some(first) = kept.iter().position(|(_, value)| *value > 0)
            && first > 0
            && reorder
        {
            let lead = kept.remove(first);
            kept.insert(0, lead);
        }

        let rebuilt: i32 = kept
            .iter()
            .filter(|(_, value)| !matches!(value, 1 | -1))
            .count() as i32
            + (kept.len() as i32 - 1)
            + (if kept[0].1 < 0 { 1 } else { 0 })
            + (if constant != 0 { 1 } else { 0 });
        if rebuilt >= operators {
            return None;
        }

        let mut sum: Option<Arc<SemanticExpression>> = None;
        for (index, value) in &kept {
            let term = &terms[*index];
            // C# `value < 0 ? -value : value`（unchecked：long.MinValue 取负仍是自身）。
            let magnitude = if *value < 0 {
                value.wrapping_neg()
            } else {
                *value
            };
            let scaled = if magnitude == 1 {
                term.atom.clone()
            } else {
                Self::binary(
                    "*",
                    term.atom.clone(),
                    Self::literal(magnitude, &expression.ty, expression),
                    expression.ty.clone(),
                    expression.evidence.clone(),
                )
            };
            sum = Some(match sum {
                None => {
                    if *value < 0 {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unary {
                                operator: Arc::from("-"),
                                operand: scaled,
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    } else {
                        scaled
                    }
                }
                Some(previous) => Self::binary(
                    if *value < 0 { "-" } else { "+" },
                    previous,
                    scaled,
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ),
            });
        }

        let sum = sum.expect("kept 非空时 sum 必有值");
        Some(if constant == 0 {
            sum
        } else if constant < 0 {
            Self::binary(
                "-",
                sum,
                Self::literal(constant.wrapping_neg(), &expression.ty, expression),
                expression.ty.clone(),
                expression.evidence.clone(),
            )
        } else {
            Self::binary(
                "+",
                sum,
                Self::literal(constant, &expression.ty, expression),
                expression.ty.clone(),
                expression.evidence.clone(),
            )
        })
    }

    /// 把 `expression × scale` 摊成「原子 × 系数」与常数，顺便数线性运算的个数；
    /// 遇到别的宽度的运算返回 false。
    fn collect(
        expression: &Arc<SemanticExpression>,
        scale: i64,
        width: i32,
        terms: &mut Vec<Term>,
        constant: &mut i64,
        operators: &mut i32,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "<<" | "*") => {
                let own_width = match &expression.ty {
                    TypeConstraint::Integer { width: own, .. } => Some(*own),
                    _ => None,
                };
                if own_width != Some(width) {
                    // C# `binary.Type is TypeConstraint.Integer && Atom(...)`：宽度不同
                    // 的整数运算整颗当原子，非整数运算直接失败。
                    return own_width.is_some() && Self::atom(expression, scale, terms);
                }
                match operator.as_ref() {
                    "+" => {
                        *operators += 1;
                        Self::collect(left, scale, width, terms, constant, operators)
                            && Self::collect(right, scale, width, terms, constant, operators)
                    }
                    "-" => {
                        *operators += 1;
                        Self::collect(left, scale, width, terms, constant, operators)
                            && Self::collect(
                                right,
                                scale.wrapping_neg(),
                                width,
                                terms,
                                constant,
                                operators,
                            )
                    }
                    "<<" => {
                        if let Some(bits) = SemanticConstants::try_int64(right)
                            && bits >= 0
                            && bits < i64::from(width)
                        {
                            *operators += 1;
                            return Self::collect(
                                left,
                                scale.wrapping_shl(bits as u32),
                                width,
                                terms,
                                constant,
                                operators,
                            );
                        }
                        Self::atom(expression, scale, terms)
                    }
                    "*" => {
                        if let Some(times) = SemanticConstants::try_int64(right) {
                            *operators += 1;
                            return Self::collect(
                                left,
                                scale.wrapping_mul(times),
                                width,
                                terms,
                                constant,
                                operators,
                            );
                        }
                        if let Some(times) = SemanticConstants::try_int64(left) {
                            *operators += 1;
                            return Self::collect(
                                right,
                                scale.wrapping_mul(times),
                                width,
                                terms,
                                constant,
                                operators,
                            );
                        }
                        Self::atom(expression, scale, terms)
                    }
                    _ => unreachable!("checked above"),
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "-"
                    && matches!(&expression.ty, TypeConstraint::Integer { width: own, .. } if *own == width) =>
            {
                *operators += 1;
                Self::collect(
                    operand,
                    scale.wrapping_neg(),
                    width,
                    terms,
                    constant,
                    operators,
                )
            }
            SemanticExpressionKind::Constant { value, .. }
                if !matches!(
                    value,
                    ConstValue::Bool(_)
                        | ConstValue::F32(_)
                        | ConstValue::F64(_)
                        | ConstValue::Str(_)
                ) && SemanticConstants::try_int64(expression).is_some() =>
            {
                let number = SemanticConstants::try_int64(expression).expect("checked above");
                *constant = constant.wrapping_add(scale.wrapping_mul(number));
                true
            }
            _ => Self::atom(expression, scale, terms),
        }
    }

    fn atom(atom: &Arc<SemanticExpression>, scale: i64, terms: &mut Vec<Term>) -> bool {
        if let Some(existing) = terms
            .iter_mut()
            .find(|term| StructuralEquality::equal_expression(&term.atom, atom))
        {
            existing.coefficient = existing.coefficient.wrapping_add(scale);
            existing.occurrences += 1;
        } else {
            let order = terms.len() as i32;
            terms.push(Term {
                atom: atom.clone(),
                coefficient: scale,
                occurrences: 1,
                order,
            });
        }

        true
    }

    /// 合并后只求值一次也不改结果的原子：局部、形参，以及它们的转换（转换是确定的：会抛的话头一次求值就抛，与原来一样）。
    fn is_pure_atom(atom: &SemanticExpression) -> bool {
        match &atom.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "zero_extend"
                        | "sign_extend"
                ) =>
            {
                Self::is_pure_atom(operand)
            }
            _ => false,
        }
    }

    /// 求值有副作用：调用（按契约无副作用的库函数、转换、内联 getter 除外）、分配、未建模的内建、await。
    fn has_effects(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call {
                    method,
                    inlined_accessor,
                    ..
                } => {
                    !KnownPureCalls::is_pure(node)
                        && *inlined_accessor != InlinedAccessorKind::Getter
                        && !method.as_ref().is_some_and(|key| {
                            matches!(key.name.as_ref(), "op_Implicit" | "op_Explicit")
                        })
                }
                SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    !SemanticSubstitution::is_select(name)
                }
                _ => false,
            })
    }

    /// 按 `width` 位有符号截断。
    fn wrap(value: i64, width: i32) -> i64 {
        if width >= 64 {
            value
        } else {
            SemanticConstants::low_bits(value, width, true)
        }
    }

    fn literal(
        value: i64,
        ty: &TypeConstraint,
        origin: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let width = match ty {
            TypeConstraint::Integer { width, .. } => *width,
            _ => 0,
        };
        Arc::new(SemanticExpression::constant(
            if width == 64 {
                ConstValue::I64(value)
            } else {
                ConstValue::I32(value as i32)
            },
            ty.clone(),
            origin.evidence.clone(),
        ))
    }

    fn binary(
        operator: &str,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(operator),
                left,
                right,
            },
            ty,
            evidence,
        })
    }
}

/// C# 嵌套的 `Term` 记录类。
struct Term {
    atom: Arc<SemanticExpression>,
    coefficient: i64,
    occurrences: i32,
    #[allow(dead_code)]
    order: i32,
}

impl IStructuredResugaringPass for StructuredLinearCombinationPass {
    fn rewrite(
        &self,
        body: Box<super::structured_ast::StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<super::structured_ast::StructuredStatement> {
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        Box::new(StructuredExpressionMap::map(
            &body,
            &|node: Arc<SemanticExpression>| Self::combine(&node).unwrap_or(node),
            none,
        ))
    }
}
