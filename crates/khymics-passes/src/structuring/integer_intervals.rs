//! Extracted from `for_loop_resugaring_pass.rs`: integer-interval proving
//! helpers (port of C# `IntegerIntervals.cs`, lines 1-339).
//!
//! NOTE: `peel` / `try_integer_value` remain in `for_loop_resugaring_pass.rs`
//! (shared with the rest of that pass) and are imported from there.

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind, Signedness,
    TypeConstraint,
};

use super::for_loop_resugaring_pass::{peel, try_integer_value};

// ---- IntegerIntervals（C# IntegerIntervals.cs lines 1-339，私有移植） ----

/// C# `IntegerIntervals.Range`（lines 10-16）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IiRange {
    low: i64,
    high: i64,
}

impl IiRange {
    fn of(value: i64) -> IiRange {
        IiRange {
            low: value,
            high: value,
        }
    }
}

/// C# `IntegerIntervals.Prove`（lines 20-112）。
pub(crate) fn ii_proves(goal: &Arc<SemanticExpression>, facts: &[Arc<SemanticExpression>]) -> bool {
    let peeled_goal = peel(goal.as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled_goal.kind
    else {
        return false;
    };
    let known: HashMap<String, IiRange> = {
        let mut known: HashMap<String, IiRange> = HashMap::new();
        for fact in facts {
            ii_constrain(fact.as_ref(), &mut known);
        }
        known
    };
    let op = operator.as_ref();
    if op == "==" || op == "!=" {
        let left_range = ii_folded(left.as_ref())
            .map(IiRange::of)
            .or_else(|| ii_evaluate(left.as_ref(), &known));
        let right_range = ii_folded(right.as_ref())
            .map(IiRange::of)
            .or_else(|| ii_evaluate(right.as_ref(), &known));
        let (Some(l), Some(r)) = (left_range, right_range) else {
            return false;
        };
        if l.low == l.high && r.low == r.high {
            return if op == "==" {
                l.low == r.low
            } else {
                l.low != r.low
            };
        }
        if op == "!=" {
            return l.high < r.low || r.high < l.low;
        }
        return (l.low == l.high && l.low >= r.low && l.low <= r.high)
            || (r.low == r.high && r.low >= l.low && r.low <= l.high);
    }
    if !matches!(op, "<" | "<=" | ">" | ">=") {
        return false;
    }
    let left_range = ii_folded(left.as_ref())
        .map(IiRange::of)
        .or_else(|| ii_evaluate(left.as_ref(), &known));
    let right_range = ii_folded(right.as_ref())
        .map(IiRange::of)
        .or_else(|| ii_evaluate(right.as_ref(), &known));
    let (Some(l), Some(r)) = (left_range, right_range) else {
        return false;
    };
    let signed_both = ii_is_signed(left.as_ref(), true) && ii_is_signed(right.as_ref(), true);
    let non_negative_both = l.low >= 0 && r.low >= 0;
    let ordered_provable = signed_both || (!signed_both && non_negative_both);
    if !ordered_provable {
        return false;
    }
    match op {
        "<" => l.high < r.low,
        "<=" => l.high <= r.low,
        ">" => l.low > r.high,
        ">=" => l.low >= r.high,
        _ => false,
    }
}

/// C# `IntegerIntervals.Constrain`（lines 125-192）。
fn ii_constrain(fact: &SemanticExpression, known: &mut HashMap<String, IiRange>) {
    let peeled = peel(fact);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return;
    };
    let op = operator.as_ref();
    if !matches!(op, "<" | "<=" | ">" | ">=" | "==" | "!=") {
        return;
    }
    let (atom, reference, atom_on_right) = if let (Some(split), Some(constant)) = (
        ii_split(left.as_ref()),
        ii_folded(right.as_ref()).or_else(|| ii_constant(right.as_ref())),
    ) {
        (split, constant, false)
    } else if let (Some(split), Some(constant)) = (
        ii_split(right.as_ref()),
        ii_folded(left.as_ref()).or_else(|| ii_constant(left.as_ref())),
    ) {
        (split, constant, true)
    } else {
        return;
    };
    let (atom_expr, offset) = atom;
    let Some(key) = ii_key(atom_expr.as_ref()) else {
        return;
    };
    let current = if let Some(existing) = known.get(&key) {
        *existing
    } else if let Some(range) = ii_atom_range(atom_expr.as_ref()) {
        range
    } else {
        return;
    };
    // x + offset OP c  =>  x OP c - offset。
    let bound = reference.checked_sub(offset);
    let Some(bound) = bound else {
        return;
    };
    let updated = match op {
        // 右边是 atom 时：c OP x + offset，要把方向翻过来。
        _ if atom_on_right => match op {
            "<" => IiRange {
                low: current.low,
                high: current.high.min(bound.saturating_sub(1)),
            },
            "<=" => IiRange {
                low: current.low,
                high: current.high.min(bound),
            },
            ">" => IiRange {
                low: current.low.max(bound.saturating_add(1)),
                high: current.high,
            },
            ">=" => IiRange {
                low: current.low.max(bound),
                high: current.high,
            },
            "==" => IiRange {
                low: current.low.max(bound),
                high: current.high.min(bound),
            },
            _ => current,
        },
        "<" => IiRange {
            low: current.low,
            high: current.high.min(bound.saturating_sub(1)),
        },
        "<=" => IiRange {
            low: current.low,
            high: current.high.min(bound),
        },
        ">" => IiRange {
            low: current.low.max(bound.saturating_add(1)),
            high: current.high,
        },
        ">=" => IiRange {
            low: current.low.max(bound),
            high: current.high,
        },
        "==" => IiRange {
            low: current.low.max(bound),
            high: current.high.min(bound),
        },
        _ => current,
    };
    if updated.low <= updated.high {
        known.insert(key, updated);
    }
}

/// C# `IntegerIntervals.Evaluate`（lines 194-291）。
fn ii_evaluate(
    expression: &SemanticExpression,
    known: &HashMap<String, IiRange>,
) -> Option<IiRange> {
    fn atom_or_known(
        expression: &SemanticExpression,
        known: &HashMap<String, IiRange>,
    ) -> Option<IiRange> {
        let key = ii_key(expression)?;
        if let Some(range) = known.get(&key) {
            return Some(*range);
        }
        ii_atom_range(expression)
    }
    let type_bounds = ii_type_range(expression);
    let value: Option<IiRange> = match &expression.kind {
        SemanticExpressionKind::Constant { .. } => ii_constant(expression).map(IiRange::of),
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } if key.name.as_ref() == "Length" => {
            if let SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                ..
            } = &receiver.kind
                && extra_lengths.is_empty()
            {
                match ii_folded(length.as_ref()) {
                    Some(c) if c >= 0 => Some(IiRange::of(c)),
                    _ => type_bounds,
                }
            } else if ii_key(expression).is_some() {
                atom_or_known(expression, known)
            } else {
                type_bounds
            }
        }
        SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Field { .. }
            if ii_key(expression).is_some() =>
        {
            atom_or_known(expression, known)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
            ii_evaluate(operand.as_ref(), known).and_then(|range| {
                range
                    .low
                    .checked_neg()
                    .zip(range.high.checked_neg())
                    .map(|(high, low)| IiRange { low, high })
            })
        }
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "sign_extend" =>
        {
            ii_evaluate(operand.as_ref(), known)
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "truncate" => {
            match ii_evaluate(operand.as_ref(), known) {
                Some(range)
                    if matches!(ii_type_range(expression), Some(bounds)
                    if range.low >= bounds.low && range.high <= bounds.high) =>
                {
                    Some(range)
                }
                other => other,
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => ii_evaluate(left.as_ref(), known)
            .zip(ii_evaluate(right.as_ref(), known))
            .and_then(|(a, b)| ii_sum(a, b)),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-" => ii_evaluate(left.as_ref(), known)
            .zip(ii_evaluate(right.as_ref(), known))
            .and_then(|(a, b)| {
                b.low
                    .checked_neg()
                    .zip(b.high.checked_neg())
                    .and_then(|(high, low)| ii_sum(a, IiRange { low, high }))
            }),
        SemanticExpressionKind::Call {
            receiver: None,
            method: Some(method),
            arguments,
            ..
        } if method.declaring_type.namespace.as_ref() == "System"
            && method.declaring_type.name.as_ref() == "Math"
            && (method.name.as_ref() == "Max" || method.name.as_ref() == "Min")
            && arguments.len() == 2
            && ii_is_signed(&arguments[0], true)
            && ii_is_signed(&arguments[1], true) =>
        {
            let a = ii_evaluate(&arguments[0], known)?;
            let b = ii_evaluate(&arguments[1], known)?;
            if method.name.as_ref() == "Max" {
                Some(IiRange {
                    low: a.low.max(b.low),
                    high: a.high.max(b.high),
                })
            } else {
                Some(IiRange {
                    low: a.low.min(b.low),
                    high: a.high.min(b.high),
                })
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" && ii_constant(right.as_ref()).is_some() => {
            let factor = ii_constant(right.as_ref())?;
            ii_evaluate(left.as_ref(), known).and_then(|range| ii_scale(range, factor))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" && ii_constant(left.as_ref()).is_some() => {
            let factor = ii_constant(left.as_ref())?;
            ii_evaluate(right.as_ref(), known).and_then(|range| ii_scale(range, factor))
        }
        _ => type_bounds,
    };
    match (value, type_bounds) {
        (Some(v), Some(bounds)) if v.low >= bounds.low && v.high <= bounds.high => Some(v),
        _ => None,
    }
}

/// C# `IntegerIntervals.Evaluate.Sum`（lines 281-284）。
fn ii_sum(a: IiRange, b: IiRange) -> Option<IiRange> {
    let low = a.low.checked_add(b.low)?;
    let high = a.high.checked_add(b.high)?;
    Some(IiRange { low, high })
}

/// C# `IntegerIntervals.Evaluate.Scale`（lines 285-290）。
fn ii_scale(range: IiRange, factor: i64) -> Option<IiRange> {
    let first = range.low.checked_mul(factor)?;
    let second = range.high.checked_mul(factor)?;
    Some(if factor < 0 {
        IiRange {
            low: second,
            high: first,
        }
    } else {
        IiRange {
            low: first,
            high: second,
        }
    })
}

/// C# `IntegerIntervals.Folded`（lines 293-318）。
fn ii_folded(expression: &SemanticExpression) -> Option<i64> {
    if ii_constant(expression).is_some() {
        return ii_constant(expression);
    }
    let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
        return None;
    };
    let op = operator.as_ref();
    if !matches!(
        op,
        "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert" | "cast"
    ) {
        return None;
    }
    let (result_width, _) = match &expression.ty {
        TypeConstraint::Integer { width, .. } => (*width, ()),
        _ => return None,
    };
    let (source_width, _) = match &operand.ty {
        TypeConstraint::Integer { width, .. } => (*width, ()),
        _ => return None,
    };
    if !(2..=64).contains(&result_width) || !(2..=64).contains(&source_width) {
        return None;
    }
    let value = ii_folded(operand.as_ref())?;
    if op == "truncate" || op == "zero_extend" {
        if source_width == 64 {
            let shift = (64 - result_width) as u32;
            return Some(((value as u64) << shift >> shift) as i64);
        }
        let mask = ((1u64 << source_width) - 1) as i64;
        let truncated = value & mask;
        if result_width >= 64 {
            return Some(truncated);
        }
        let shift = (64 - result_width) as u32;
        return Some((truncated << shift) >> shift);
    }
    if op == "sign_extend" {
        if source_width == 64 {
            return Some(value);
        }
        let shift = (64 - source_width) as u32;
        return Some((value << shift) >> shift);
    }
    // int_convert / uint_convert / cast：按结果宽截断后以结果宽有符号重读。
    if result_width >= 64 {
        return Some(value);
    }
    let mask = ((1u64 << result_width) - 1) as i64;
    let shift = (64 - result_width) as u32;
    Some(((value & mask) << shift) >> shift)
}

/// C# `IntegerIntervals.Split`（lines 320-339）。
fn ii_split(expression: &SemanticExpression) -> Option<(Arc<SemanticExpression>, i64)> {
    let peeled_left: Arc<SemanticExpression> = match &expression.kind {
        SemanticExpressionKind::Unary { operator, operand }
            if operator.as_ref() == "sign_extend" =>
        {
            operand.clone()
        }
        _ => Arc::new(expression.clone()),
    };
    if ii_key(peeled_left.as_ref()).is_some() {
        return Some((peeled_left, 0));
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    let op = operator.as_ref();
    if !matches!(op, "+" | "-") {
        return None;
    }
    if ii_key(left.as_ref()).is_some()
        && let Some(offset) = ii_constant(right.as_ref())
    {
        if op == "+" {
            return Some((left.clone(), offset));
        }
        let negated = offset.checked_neg()?;
        return Some((left.clone(), negated));
    }
    if op == "+"
        && ii_key(right.as_ref()).is_some()
        && let Some(leading) = ii_constant(left.as_ref())
    {
        return Some((right.clone(), leading));
    }
    None
}

/// C# `IntegerIntervals.Key`（lines 341-366）。
fn ii_key(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } if key.name.as_ref() == "Length"
            && matches!(receiver.kind, SemanticExpressionKind::NewArray { .. })
            && ManagedArrayType::rank_of_name(key.declaring_type.name.as_ref()) >= 1 =>
        {
            None
        }
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
            ..
        } => {
            if key.name.as_ref() == "Length"
                && !*is_static
                && let Some(receiver) = receiver
                && let SemanticExpressionKind::NewArray { extra_lengths, .. } = &receiver.kind
                && !extra_lengths.is_empty()
            {
                return None;
            }
            ii_path(expression)
        }
        _ => None,
    }
}

/// C# `IntegerIntervals.Path`（lines 368-393）。
fn ii_path(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
        SemanticExpressionKind::Field {
            key,
            is_static: true,
            ..
        } => Some(format!("S{:?}:{}", key.declaring_type, key.name)),
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } => {
            let owner = ii_path(receiver.as_ref())?;
            Some(format!("{}.{:?}:{}", owner, key.declaring_type, key.name))
        }
        _ => None,
    }
}

/// C# `IntegerIntervals.AtomRange`（lines 395-408）。
fn ii_atom_range(atom: &SemanticExpression) -> Option<IiRange> {
    if let Some(key) = ii_key(atom) {
        if let SemanticExpressionKind::Field { .. } = &atom.kind {
            return ii_type_range(atom);
        }
        if key.starts_with('N') {
            return Some(IiRange {
                low: 0,
                high: i32::MAX as i64,
            });
        }
        return ii_type_range(atom);
    }
    None
}

/// C# `IntegerIntervals.Constant`（lines 410-413）。
fn ii_constant(expression: &SemanticExpression) -> Option<i64> {
    if let SemanticExpressionKind::Constant { value, .. } = &expression.kind {
        return try_integer_value(value);
    }
    None
}

/// C# `IntegerIntervals.IsSigned`（lines 415-433）。
fn ii_is_signed(expression: &SemanticExpression, unknown: bool) -> bool {
    if let SemanticExpressionKind::Constant { value, .. } = &expression.kind
        && !matches!(value, ConstValue::Bool(_))
    {
        return true;
    }
    let TypeConstraint::Integer {
        width,
        is_character,
        signedness,
        ..
    } = &expression.ty
    else {
        return false;
    };
    (2..=64).contains(width)
        && !is_character
        && (*signedness == Signedness::Signed || (unknown && *signedness == Signedness::Unknown))
}

/// C# `IntegerIntervals.TypeRange`（lines 435-466）。
fn ii_type_range(expression: &SemanticExpression) -> Option<IiRange> {
    match &expression.ty {
        TypeConstraint::Integer {
            width,
            is_character,
            signedness,
            ..
        } if *signedness != Signedness::Unsigned && !is_character && *width == 64 => {
            Some(IiRange {
                low: i64::MIN,
                high: i64::MAX,
            })
        }
        TypeConstraint::Integer {
            width,
            is_character,
            signedness,
            ..
        } if *signedness != Signedness::Unsigned && !is_character && (2..64).contains(width) => {
            let max = (1i64 << (width - 1)) - 1;
            let min = -(1i64 << (width - 1));
            Some(IiRange {
                low: min,
                high: max,
            })
        }
        _ if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) => Some(IiRange {
            low: i64::MIN,
            high: i64::MAX,
        }),
        _ => None,
    }
}
