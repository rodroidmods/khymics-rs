//! Port of `Khymics.Decompiler/Structuring/FloatPolynomial.cs` (231 lines):
//! 浮点式子按加法、乘法展开成的多项式：SLP 把同一个值换着操作数顺序算两遍（`a * b + c * d` 与 `d * c + b * a`）、中间拆出局部（`t = a * b; t + c * d`）之后，
//! 结构上不同的式子在这里才是同一个值。项是若干原子的积（原子按键排序），系数是常数；展开的项太多、读到认不出的东西时为 null，调用方按「不知道」处理。

use std::collections::HashMap;
use std::fmt;

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;

use super::value_function_templates::ValueFunctionTemplates;

const MAXIMUM_TERMS: usize = 96;
const TOLERANCE: f64 = 1e-9;

/// C# `FloatPolynomial`（internal sealed）。
pub struct FloatPolynomial {
    terms: HashMap<String, f64>,
}

impl FloatPolynomial {
    fn new(terms: HashMap<String, f64>) -> Self {
        Self { terms }
    }

    /// 两颗式子是不是同一个多项式。`resolve` 把局部换成它的值（换不了就原样返回）。
    pub fn same<F>(left: &SemanticExpression, right: &SemanticExpression, resolve: &F) -> bool
    where
        F: Fn(&SemanticExpression) -> SemanticExpression,
    {
        match (Self::of(left, resolve), Self::of(right, resolve)) {
            (Some(a), Some(b)) => a.equals(&b),
            _ => false,
        }
    }

    pub fn of<F>(expression: &SemanticExpression, resolve: &F) -> Option<FloatPolynomial>
    where
        F: Fn(&SemanticExpression) -> SemanticExpression,
    {
        Self::expand(expression, resolve, 0)
    }

    pub fn equals(&self, other: &FloatPolynomial) -> bool {
        for (term, coefficient) in &self.terms {
            if (coefficient - other.terms.get(term).copied().unwrap_or(0.0)).abs() > TOLERANCE {
                return false;
            }
        }

        other.terms.keys().all(|term| self.terms.contains_key(term))
    }

    fn expand<F>(
        expression: &SemanticExpression,
        resolve: &F,
        depth: i32,
    ) -> Option<FloatPolynomial>
    where
        F: Fn(&SemanticExpression) -> SemanticExpression,
    {
        if depth > 24 {
            return None;
        }

        let value = resolve(expression);
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => match Self::try_number(&value) {
                Some(number) => Some(Self::scalar(number)),
                None => None,
            },
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::expand(operand, resolve, depth + 1).map(|expanded| expanded.scaled(-1.0))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                let left_expanded = Self::expand(left, resolve, depth + 1)?;
                if operator.as_ref() == "/f" {
                    // 除以常数是乘系数；除以别的东西，除数整颗算一个原子（`a / m` 与 `a * (1 / m)` 不合并，这里不需要）。
                    if let Some(divisor) = Self::try_number(&resolve(right)) {
                        return if divisor == 0.0 {
                            None
                        } else {
                            Some(left_expanded.scaled(1.0 / divisor))
                        };
                    }

                    return Self::key(right, resolve, depth + 1)
                        .map(|denominator| {
                            left_expanded.times(&Self::atom(&format!("1/{denominator}")))
                        })
                        .flatten();
                }

                let right_expanded = Self::expand(right, resolve, depth + 1)?;
                match operator.as_ref() {
                    "+f" => left_expanded.plus(&right_expanded, 1.0),
                    "-f" => left_expanded.plus(&right_expanded, -1.0),
                    _ => left_expanded.times(&right_expanded),
                }
            }
            _ => Self::key(&value, resolve, depth + 1).map(|key| Self::atom(&key)),
        }
    }

    /// 原子的键：相同的键读到相同的值（局部按编号，字段按接收者和名字，数学函数按名字和实参的多项式）。
    fn key<F>(expression: &SemanticExpression, resolve: &F, depth: i32) -> Option<String>
    where
        F: Fn(&SemanticExpression) -> SemanticExpression,
    {
        let value = resolve(expression);
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
            SemanticExpressionKind::Field {
                key,
                is_static: true,
                ..
            } => Some(format!("{}::{}", key.declaring_type.name, key.name)),
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } => {
                Self::key(receiver, resolve, depth + 1).map(|owner| format!("{owner}.{}", key.name))
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } if arguments.is_empty() && InlinedAccessorPurity::is_pure_load(&value) => {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    ..
                } = &value.kind
                else {
                    unreachable!("checked above")
                };
                Self::key(receiver, resolve, depth + 1).map(|target| {
                    format!(
                        "{target}.{}()",
                        method
                            .as_ref()
                            .map(|method| method.name.as_ref())
                            .unwrap_or(display_name.as_ref())
                    )
                })
            }
            SemanticExpressionKind::Call { .. } if ValueFunctionTemplates::is_math(&value) => {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    arguments,
                    ..
                } = &value.kind
                else {
                    unreachable!("checked above")
                };
                let mut expanded_arguments: Vec<String> = Vec::new();
                for argument in arguments.iter() {
                    expanded_arguments
                        .push(format!("{}", Self::expand(argument, resolve, depth + 1)?));
                }

                let method_name = method
                    .as_ref()
                    .map(|method| method.name.as_ref())
                    .unwrap_or(display_name.as_ref());
                if matches!(method_name, "Min" | "Max") {
                    expanded_arguments.sort();
                }

                Some(format!("{}({})", method_name, expanded_arguments.join(",")))
            }
            _ => None,
        }
    }

    fn scalar(number: f64) -> FloatPolynomial {
        if number == 0.0 {
            FloatPolynomial::new(HashMap::new())
        } else {
            let mut terms = HashMap::new();
            terms.insert(String::new(), number);
            FloatPolynomial::new(terms)
        }
    }

    fn atom(key: &str) -> FloatPolynomial {
        let mut terms = HashMap::new();
        terms.insert(key.to_string(), 1.0);
        FloatPolynomial::new(terms)
    }

    fn scaled(&self, factor: f64) -> FloatPolynomial {
        FloatPolynomial::new(
            self.terms
                .iter()
                .map(|(key, value)| (key.clone(), value * factor))
                .collect(),
        )
    }

    fn plus(&self, other: &FloatPolynomial, sign: f64) -> Option<FloatPolynomial> {
        let mut sum = self.terms.clone();
        for (term, coefficient) in &other.terms {
            let next = sum.get(term).copied().unwrap_or(0.0) + sign * coefficient;
            if next.abs() <= TOLERANCE {
                sum.remove(term);
            } else {
                sum.insert(term.clone(), next);
            }
        }

        if sum.len() > MAXIMUM_TERMS {
            None
        } else {
            Some(FloatPolynomial::new(sum))
        }
    }

    fn times(&self, other: &FloatPolynomial) -> Option<FloatPolynomial> {
        if self.terms.len() * other.terms.len() > MAXIMUM_TERMS {
            return None;
        }

        let mut product: HashMap<String, f64> = HashMap::new();
        for (left, a) in &self.terms {
            for (right, b) in &other.terms {
                let term = Self::join(left, right);
                let next = product.get(&term).copied().unwrap_or(0.0) + a * b;
                if next.abs() <= TOLERANCE {
                    product.remove(&term);
                } else {
                    product.insert(term, next);
                }
            }
        }

        Some(FloatPolynomial::new(product))
    }

    fn join(left: &str, right: &str) -> String {
        if left.is_empty() {
            return right.to_string();
        }

        if right.is_empty() {
            return left.to_string();
        }

        let mut atoms: Vec<&str> = left.split('·').chain(right.split('·')).collect();
        atoms.sort();
        atoms.join("·")
    }

    fn try_number(expression: &SemanticExpression) -> Option<f64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };

        match value {
            ConstValue::F32(single) => Some(*single as f64),
            ConstValue::F64(wide) => Some(*wide),
            ConstValue::I32(number) => Some(*number as f64),
            ConstValue::I64(number) => Some(*number as f64),
            ConstValue::I16(number) => Some(*number as f64),
            ConstValue::I8(number) => Some(*number as f64),
            ConstValue::U8(number) => Some(*number as f64),
            _ => None,
        }
    }
}

impl fmt::Display for FloatPolynomial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut pairs: Vec<(&String, &f64)> = self.terms.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        let rendered: Vec<String> = pairs
            .iter()
            .map(|(key, value)| format!("{}*{}", format_number(**value), key))
            .collect();
        write!(formatter, "{}", rendered.join("+"))
    }
}

/// C# `pair.Value.ToString("R", InvariantCulture)`：最短往返表示（Rust `{}` 同形）。
fn format_number(value: f64) -> String {
    format!("{value}")
}
