//! Port of `Khymics.Decompiler/Structuring/StructuredRemainderPass.cs` (241 lines):
//! 除数是变量的取余写回 `%`：ARM64 没有取余指令，`n % d` 编成 `sdiv q, n, d; msub r, q, d, n`，
//! 内联之后是 `n - n / d * d`（乘法两边可对调；无符号的 `/u` 对 `%u`）。C# 的 `%` 正是按这个式子定义的
//! （商向零截断），除数为 0 时两种写法在同一处抛。两处 n、两处 d 结构相同、求值不写任何东西（多出来的那份只是同一个值又读一遍）、
//! 商与差同宽才收；常数除数先由 `Semantics.IntegerStrengthFolding` 从 magic 乘法收成 `n % 7`，不经过这里。
//! （colordots RepeatLevelSO、g2 Slingshot / LevelSequenceData、sa MiniMap 的 `i - i / length * length`。）
//! 反过来减（`n / d * d - n + c`，InstCombine 把 `c - n % d` 的两次减法摊开）是 `c - n % d`。
//! 有符号数除以 2 的幂：负数要先加 2^k - 1（`csel` 选）再移位 / 清低位，`(x < 0 ? x + 3 : x) & -4` 是 `x / 4 * 4`，`>> 2` 是 `x / 4`；
//! `x - …` 接着就是 `x % 4`。x 经过常数偏移的局部时（`y = n - 1; (y < 0 ? n + 6 : y)`，LSR 留下的）按偏移比。
//!
//! NOTE(port): C# 普查来自 `StructuredComponentwiseVectorPass.Count(body)`
//! （`StructuredComponentwiseVectorPass.cs:127-430`，该趟尚未移植）；本文件按原式
//! 逐字移植其中对本趟有影响的 Writes/Values/Parameters 普查面为本地 `StructuredComponentwiseVectorPass::count`（P3-11 回接真实 Census）
//! （整颗赋值、值类型字段写按其根计两次、for/foreach/using/catch 定义、
//! ref/out 实参、值类型接收者实例调用、`pre_inc`/`post_inc` 等、
//! lambda 捕获均按原文计数）。C# 普查的 `ReadBeforeDefinition`/`SettledAtDefinition`/
//! `HasHeapMutation`/`WrittenFieldNames` 本趟不读，Order 段不影响 Writes/Values/Parameters，
//! 故此处省略（与 `structured_integer_bits_pass.rs` 的 `Census` 同口径，待
//! `StructuredComponentwiseVectorPass` 落地后换回其 `Count`）。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    Signedness, TypeConstraint,
};

use crate::semantics::integer_strength_folding::IntegerStrengthFolding;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_componentwise_vector_pass::{Census, StructuredComponentwiseVectorPass};
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredRemainderPass : IStructuredResugaringPass`。
pub struct StructuredRemainderPass;

impl Default for StructuredRemainderPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredRemainderPass {
    pub fn new() -> Self {
        Self
    }

    /// `(x < 0 ? x + 2^k - 1 : x) & -2^k` → `x / 2^k * 2^k`；`>> k` → `x / 2^k`。
    fn power_of_two_division(
        expression: &Arc<SemanticExpression>,
        census: &Census,
    ) -> Option<Arc<SemanticExpression>> {
        let (selected, amount) = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&" | ">>") => {
                match Self::select_behind(left, census) {
                    Some(select) => (Some(select), right.clone()),
                    None if operator.as_ref() == "&" => {
                        (Self::select_behind(right, census), left.clone())
                    }
                    None => (None, right.clone()),
                }
            }
            _ => (None, expression.clone()),
        };
        let selected = selected?;
        if !matches!(
            selected.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) || !matches!(amount, _)
        {
            return None;
        }

        let (condition, yes, no) = match &selected.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => (
                arguments[0].clone(),
                arguments[1].clone(),
                arguments[2].clone(),
            ),
            _ => return None,
        };
        let rounded = match &expression.kind {
            SemanticExpressionKind::Binary { .. } => expression.clone(),
            _ => return None,
        };
        let constant = SemanticConstants::try_int64(&amount)?;
        let (cond_operator, tested, zero) = match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | ">=") => {
                (operator.clone(), (**left).clone(), (**right).clone())
            }
            _ => return None,
        };
        if SemanticConstants::try_int64(&zero) != Some(0) {
            return None;
        }

        // `x < 0 ? x + 3 : x` 和 `x >= 0 ? x : x + 3` 是同一回事。
        let (when_true, when_false) = if cond_operator.as_ref() == "<" {
            (yes, no)
        } else {
            (no, yes)
        };
        let width = match &when_false.ty {
            TypeConstraint::Integer {
                width, signedness, ..
            } if *signedness != Signedness::Unsigned => *width,
            _ => return None,
        };
        if !StructuralEquality::equal_expression(
            &Self::unconverted(&Arc::new(tested.clone())),
            &Self::unconverted(&Arc::new(when_false.clone())),
        ) || !Self::reads_only(&when_false)
        {
            return None;
        }

        // 掩码可能按 32 位无符号记（4294967294 就是 -2）。
        let mask = if width == 32 {
            i64::from(constant as i32)
        } else {
            constant
        };
        let rounded_operator = match &rounded.kind {
            SemanticExpressionKind::Binary { operator, .. } => operator.clone(),
            _ => unreachable!("checked above"),
        };
        let (divisor, multiple) = if rounded_operator.as_ref() == "&" {
            let negated = mask.wrapping_neg();
            (
                if mask < 0 && (negated & negated.wrapping_sub(1)) == 0 {
                    negated
                } else {
                    0
                },
                true,
            )
        } else if constant > 0 && constant < 63 {
            (1i64.wrapping_shl(constant as u32), false)
        } else {
            (0, false)
        };
        let Some(biased) = Self::offset(&Arc::new(when_true.clone()), census) else {
            return None;
        };
        let Some(plain) = Self::offset(&Arc::new(when_false.clone()), census) else {
            return None;
        };
        if divisor < 2
            || !StructuralEquality::equal_expression(&biased.0, &plain.0)
            || biased.1.wrapping_sub(plain.1) != divisor - 1
        {
            return None;
        }

        let size = Arc::new(SemanticExpression::constant(
            ConstValue::I64(divisor),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: rounded.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            rounded.evidence.clone(),
        ));
        let quotient = Self::binary(
            "/",
            Arc::new(when_false.clone()),
            size.clone(),
            rounded.ty.clone(),
            rounded.evidence.clone(),
        );
        Some(if multiple {
            Self::binary(
                "*",
                quotient,
                size,
                rounded.ty.clone(),
                rounded.evidence.clone(),
            )
        } else {
            quotient
        })
    }

    /// 这个操作数就是一次选择，或者是只赋值一次、值是选择的局部（选择算好之后隔了几句才移位，`int n2 = (n >= 0) ? n : (len + 1); … n2 >> 2`）：
    /// 选择读到的东西也都只赋值一次时，在移位这里重新读还是同一个值。
    fn select_behind(
        operand: &Arc<SemanticExpression>,
        census: &Census,
    ) -> Option<Arc<SemanticExpression>> {
        match &operand.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(operand.clone()),
            SemanticExpressionKind::Local { id, .. }
                if census.writes.get(id).copied().unwrap_or(0) == 1 =>
            {
                let value = census.values.get(id)?;
                let (yes, no) = match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "ssa.select" | "cselect")
                        && arguments.len() == 3 =>
                    {
                        (&arguments[1], &arguments[2])
                    }
                    _ => return None,
                };
                if Self::reads_unchanging(yes, census) && Self::reads_unchanging(no, census) {
                    Some(value.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 整数之间不比 32 位窄的转换去掉：`w` 上的测试常写成 `truncate(x) < 0`。
    fn unconverted(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            let next = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "truncate" | "int_convert" | "sign_extend" | "zero_extend"
                    ) && matches!(&current.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
                        && matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width >= 32) =>
                {
                    operand.clone()
                }
                _ => return current,
            };
            current = next;
        }
    }

    fn reads_unchanging(expression: &SemanticExpression, census: &Census) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                census.writes.get(id).copied().unwrap_or(0) <= 1
            }
            SemanticExpressionKind::Parameter { index, .. } => !census.parameters.contains(index),
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::reads_unchanging(left, census) && Self::reads_unchanging(right, census)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::reads_unchanging(operand, census)
            }
            // 数组长度不会变，只要手里还是那个数组。
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if key.name.as_ref() == "Length" => Self::reads_unchanging(receiver, census),
            _ => false,
        }
    }

    /// 式子写成「根 + 常数」：穿过只赋值一次、值是常数偏移的局部。
    fn offset(
        expression: &Arc<SemanticExpression>,
        census: &Census,
    ) -> Option<(SemanticExpression, i64)> {
        let mut current = (**expression).clone();
        let mut offset: i64 = 0;
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => {
                    if let Some(added) = SemanticConstants::try_int64(right) {
                        current = (**left).clone();
                        offset = offset.wrapping_add(added);
                        continue;
                    }
                    if let Some(added) = SemanticConstants::try_int64(left) {
                        current = (**right).clone();
                        offset = offset.wrapping_add(added);
                        continue;
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "-" => {
                    if let Some(taken) = SemanticConstants::try_int64(right) {
                        current = (**left).clone();
                        offset = offset.wrapping_sub(taken);
                        continue;
                    }
                }
                SemanticExpressionKind::Local { id, .. }
                    if census.writes.get(id).copied().unwrap_or(0) == 1 =>
                {
                    if let Some(value) = census.values.get(id)
                        && matches!(&value.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-"))
                    {
                        current = (**value).clone();
                        continue;
                    }
                }
                SemanticExpressionKind::Unary { .. } => {
                    let arc = Arc::new(current.clone());
                    let unconverted = Self::unconverted(&arc);
                    if !Arc::ptr_eq(&unconverted, &arc) {
                        current = (*unconverted).clone();
                        continue;
                    }
                }
                _ => {}
            }

            break;
        }

        Some((current, offset))
    }

    fn remainder(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // c + (n / d * d - n)、(n / d * d - n) + c 都是 c - n % d。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "+"
        {
            for (constant, rest) in [(left.clone(), right.clone()), (right.clone(), left.clone())] {
                if matches!(constant.kind, SemanticExpressionKind::Constant { .. })
                    && let SemanticExpressionKind::Binary {
                        operator: rest_operator,
                        left: reversed,
                        right: dividend,
                    } = &rest.kind
                    && rest_operator.as_ref() == "-"
                    && matches!(&reversed.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "*")
                    && let Some(remainder) = Self::of_quotient(reversed, dividend, &rest.ty)
                {
                    return Self::binary(
                        "-",
                        constant,
                        remainder,
                        expression.ty.clone(),
                        expression.evidence.clone(),
                    );
                }
            }

            return expression;
        }

        // n == n / d * d 问的是整除：n % d == 0。
        if let SemanticExpressionKind::Binary {
            operator,
            left: compared,
            right: multiple,
        } = &expression.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && matches!(&multiple.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "*")
            && matches!(compared.ty, TypeConstraint::Integer { .. })
            && let Some(divisibility) = Self::of_quotient(multiple, compared, &compared.ty)
        {
            let zero = Arc::new(SemanticExpression::constant(
                ConstValue::I64(0),
                compared.ty.clone(),
                expression.evidence.clone(),
            ));
            // C# `test with { Left = ..., Right = Constant(0, compared.Type, test.Evidence) }`：
            // 常数的类型是 compared.Type，但比较节点其余面（运算符/证据）不变。
            return Self::binary(
                operator.as_ref(),
                divisibility,
                zero,
                expression.ty.clone(),
                expression.evidence.clone(),
            );
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right: product,
        } = &expression.kind
            && operator.as_ref() == "-"
            && matches!(&product.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "*")
            && let Some(result) = Self::of_quotient(product, left, &expression.ty)
        {
            return result;
        }

        expression
    }

    /// `product` 是 `n / d * d`（两边可对调）、n 是 `dividend` 时给出 `n % d`。
    fn of_quotient(
        product: &Arc<SemanticExpression>,
        dividend: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let width = match ty {
            TypeConstraint::Integer { width, .. } => *width,
            _ => return None,
        };
        if !Self::reads_only(dividend) {
            return None;
        }

        let (product_left, product_right) = match &product.kind {
            SemanticExpressionKind::Binary { left, right, .. } => (left.clone(), right.clone()),
            _ => return None,
        };
        for (quotient, divisor) in [
            (product_left.clone(), product_right.clone()),
            (product_right, product_left.clone()),
        ] {
            let (div_operator, div_left, div_right) = match &quotient.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "/" | "/u") => {
                    (operator.clone(), left.clone(), right.clone())
                }
                _ => continue,
            };
            if matches!(&quotient.ty, TypeConstraint::Integer { width: quotient_width, .. } if *quotient_width == width)
                && StructuralEquality::equal_expression(&div_left, dividend)
                && StructuralEquality::equal_expression(&div_right, &divisor)
                && Self::reads_only(&divisor)
            {
                return Some(Self::binary(
                    if div_operator.as_ref() == "/u" {
                        "%u"
                    } else {
                        "%"
                    },
                    dividend.clone(),
                    divisor,
                    ty.clone(),
                    product.evidence.clone(),
                ));
            }
        }

        None
    }

    /// 求值不写任何东西：常数、局部、形参，字段 / 元素读，getter 折出的读，以及它们上的非变异运算（排除 `++`/`--`）。
    pub fn reads_only(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::reads_only(receiver),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::reads_only(array)
                    && Self::reads_only(index)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::reads_only(second))
                    && extra_indices.iter().all(|extra| Self::reads_only(extra))
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::reads_only(left) && Self::reads_only(right)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if !matches!(
                    operator.as_ref(),
                    "++" | "--" | "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                ) =>
            {
                Self::reads_only(operand)
            }
            SemanticExpressionKind::Call {
                inlined_accessor,
                arguments,
                receiver,
                ..
            } if *inlined_accessor == InlinedAccessorKind::Getter && arguments.is_empty() => {
                match receiver {
                    None => true,
                    Some(receiver) => Self::reads_only(receiver),
                }
            }
            _ => false,
        }
    }

    /// 既不写也不可能抛异常的纯读表达式（用于安全删除 `left && false` / `left || true`）。
    pub fn reads_only_non_throwing(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            // 静态字段读可能触发 .cctor 副作用或抛 TypeInitializationException，不可静默删除。
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::reads_only_non_throwing(receiver)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                key: _,
            } if matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) =>
            {
                true
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                Self::reads_only_non_throwing(left) && Self::reads_only_non_throwing(right)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if !matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "++"
                        | "--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) =>
            {
                Self::reads_only_non_throwing(operand)
            }
            _ => false,
        }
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

impl IStructuredResugaringPass for StructuredRemainderPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let census = StructuredComponentwiseVectorPass::count(&body);
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        Box::new(StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                let rewritten = IntegerStrengthFolding::rewrite_constant_division(&expression);
                Self::remainder(
                    Self::power_of_two_division(&rewritten, &census).unwrap_or_else(|| {
                        IntegerStrengthFolding::rewrite_constant_division(&expression)
                    }),
                )
            },
            none,
        ))
    }
}

// NOTE(port): Census 面已回接真实 `StructuredComponentwiseVectorPass::count`（P3-11）。
