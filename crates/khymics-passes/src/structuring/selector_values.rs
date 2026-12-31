//! Port of `Khymics.Decompiler/Structuring/SelectorValues.cs` (218 lines):
//! 整数值集合（按值排好的不相交闭区间）与选择子比较判定。块图上的比较树
//! （`compare_tree_switching.rs`）与语法树上的判定树共用同一份面。
//!
//! 公开面与 `compare_tree_switching.rs` 既有内联副本逐字一致（方法名与签名）；
//! 该文件里的内联副本待 lead 去重时改为引用本模块。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_constants::SemanticConstants;

/// 整数值集合：按值排好的不相交闭区间。选择子上的判定树（块图上的、语法树上的）按它一路劈值域。
/// C# `SelectorValues`。
#[derive(Clone, Debug, PartialEq)]
pub struct SelectorValues {
    ranges: Vec<(i64, i64)>,
}

impl SelectorValues {
    /// C# `SelectorValues.None`。
    pub fn none() -> Self {
        Self { ranges: Vec::new() }
    }

    /// C# `SelectorValues.All`。
    pub fn all() -> Self {
        Self {
            ranges: vec![(i64::MIN, i64::MAX)],
        }
    }

    /// C# `SelectorValues.NonNegative`。
    pub fn non_negative() -> Self {
        Self {
            ranges: vec![(0, i64::MAX)],
        }
    }

    /// C# `IsEmpty`。
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// C# `Single(value)`。
    pub fn single(value: i64) -> Self {
        Self {
            ranges: vec![(value, value)],
        }
    }

    /// C# `Relation(relation, constant)`。
    pub fn relation(relation: &str, constant: i64) -> Self {
        match relation {
            "==" => Self::single(constant),
            "!=" => Self::all().except(&Self::single(constant)),
            "<" => {
                if constant == i64::MIN {
                    Self::none()
                } else {
                    Self {
                        ranges: vec![(i64::MIN, constant - 1)],
                    }
                }
            }
            "<=" => Self {
                ranges: vec![(i64::MIN, constant)],
            },
            ">" => {
                if constant == i64::MAX {
                    Self::none()
                } else {
                    Self {
                        ranges: vec![(constant + 1, i64::MAX)],
                    }
                }
            }
            ">=" => Self {
                ranges: vec![(constant, i64::MAX)],
            },
            _ => Self::none(),
        }
    }

    /// C# `Union(other)`。
    pub fn union(&self, other: &SelectorValues) -> Self {
        let mut ranges = self.ranges.clone();
        ranges.extend(other.ranges.iter().copied());
        Self::normalize(ranges)
    }

    /// C# `Intersect(other)`。
    pub fn intersect(&self, other: &SelectorValues) -> Self {
        let mut result: Vec<(i64, i64)> = Vec::new();
        for (low, high) in self.ranges.iter().copied() {
            for (other_low, other_high) in other.ranges.iter().copied() {
                let from = low.max(other_low);
                let to = high.min(other_high);
                if from <= to {
                    result.push((from, to));
                }
            }
        }

        Self::normalize(result)
    }

    /// C# `Except(other)`。
    pub fn except(&self, other: &SelectorValues) -> Self {
        let mut result: Vec<(i64, i64)> = self.ranges.clone();
        for (cut_low, cut_high) in other.ranges.iter().copied() {
            let mut next: Vec<(i64, i64)> = Vec::new();
            for (low, high) in result.iter().copied() {
                if cut_high < low || cut_low > high {
                    next.push((low, high));
                    continue;
                }

                if cut_low > low {
                    next.push((low, cut_low - 1));
                }

                if cut_high < high {
                    next.push((cut_high + 1, high));
                }
            }

            result = next;
        }

        Self::normalize(result)
    }

    /// 有限且不超过 `limit` 个值时列出来，否则 `None`（C# `Enumerate(limit)`）。
    pub fn enumerate(&self, limit: i32) -> Option<Vec<i64>> {
        let mut values: Vec<i64> = Vec::new();
        for (low, high) in self.ranges.iter().copied() {
            // C# 的 `high - low >= limit` 在满域时回绕为负、靠后面的 Min/Max 检查兜住；
            // 这里用 i128 差值取同一结论，且不溢出。
            if (high as i128 - low as i128) >= limit as i128 || low == i64::MIN || high == i64::MAX
            {
                return None;
            }

            let mut value = low;
            loop {
                values.push(value);
                if values.len() > limit as usize {
                    return None;
                }
                if value == high {
                    break;
                }
                value += 1;
            }
        }

        if values.is_empty() {
            None
        } else {
            Some(values)
        }
    }

    fn normalize(ranges: Vec<(i64, i64)>) -> Self {
        let mut sorted = ranges;
        sorted.sort_by_key(|range| range.0);
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for range in sorted.iter().copied() {
            if !merged.is_empty() {
                let last = merged.last_mut().expect("checked above");
                if last.1 == i64::MAX {
                    continue;
                }
                if range.0 <= last.1 + 1 {
                    last.1 = last.1.max(range.1);
                    continue;
                }
            }
            merged.push(range);
        }

        Self { ranges: merged }
    }
}

/// 选择子与整数常量的比较：哪一侧是选择子、条件成立时选择子取哪些值。块图上的比较树和语法树上的判定树共用。
/// C# `SelectorTests`。
pub struct SelectorTests;

impl SelectorTests {
    /// 一次比较（常量一侧已经拆出来，`flipped` 为真时常量在左）成立的值集合。关系比较第一次见到时定下有无符号，
    /// 有符号与无符号不混用、无符号不和负常量比；相等比较给出 case 标签的样板（`label`：比较里那颗常量）。
    /// 不是这几种比较、或有无符号对不上时为 `None`，三个状态都不动。
    pub fn comparison(
        op: &str,
        constant: i64,
        flipped: bool,
        label: &Arc<SemanticExpression>,
        unsigned_mode: &mut Option<bool>,
        saw_relation: &mut bool,
        label_template: &mut Option<Arc<SemanticExpression>>,
    ) -> Option<SelectorValues> {
        let unsigned = op.ends_with('u');
        let relation = if unsigned { &op[..op.len() - 1] } else { op };
        if matches!(relation, "<" | "<=" | ">" | ">=") {
            if unsigned_mode.is_some_and(|mode| mode != unsigned) || (unsigned && constant < 0) {
                return None;
            }

            *unsigned_mode = Some(unsigned);
            *saw_relation = true;
        } else if unsigned || !matches!(relation, "==" | "!=") {
            return None;
        } else if label_template.is_none() {
            *label_template = Some(label.clone());
        }

        let holds = SelectorValues::relation(
            if flipped {
                Self::flip(relation)
            } else {
                relation
            },
            constant,
        );
        if *unsigned_mode == Some(true) {
            Some(holds.intersect(&SelectorValues::non_negative()))
        } else {
            Some(holds)
        }
    }

    /// C# `Flip(relation)`。
    pub fn flip(relation: &str) -> &str {
        match relation {
            "<" => ">",
            "<=" => ">=",
            ">" => "<",
            ">=" => "<=",
            _ => relation,
        }
    }

    /// 能当选择子的表达式：局部、形参或字段（宽度转换剥掉），类型是整数 / 枚举 / 值类型。
    pub fn is_selector(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            Self::peel(expression).kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) && matches!(
            expression.ty,
            TypeConstraint::Enum { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::ManagedValue { .. }
        )
    }

    /// C# `Peel(expression)`。
    pub fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let current = IntegerWidthMasks::peel_widening(expression);
        IntegerWidthMasks::try_peel(&current, None).unwrap_or(current)
    }

    /// C# `SameSelector(left, right)`。
    pub fn same_selector(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&Self::peel(left).kind, &Self::peel(right).kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_selector(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// C# `TryConstant(expression, out value)`。
    pub fn try_constant(expression: &Arc<SemanticExpression>) -> Option<i64> {
        SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(expression))
    }
}
