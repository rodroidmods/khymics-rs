//! Port of `Khymics.Decompiler/Structuring/SwitchBoundsGuardPass.cs` (201 lines):
//! 拆掉包着 jump table 的上界守卫：`if (idx <= N) { switch (idx) { … } }`，所有 case 都在界内、default 为空、if 里没有别的语句时，
//! 越界值原来跳过整段，现在走空 default，结果一样（clang 的 `cmp idx, #N; b.hi default; br table`，源码只有那张 switch）。
//! 判据见 `SwitchGuardHoistPass::try_unwrap_bounds`。这是值域推理：控制流等价闸门按路径比较、看不出守卫多余，
//! 所以单独成趟、不当作 `IControlFlowRewrite`（RFFragment.SetFragmentProperties 的两层守卫曾一直被撤回）。

use std::sync::Arc;

use std::collections::HashSet;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_dump::StructuredDump;
use super::structured_labels::StructuredLabels;
use super::structured_jump_scopes::FreeJumps;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use super::switch_guard_hoist_pass::SwitchGuardHoistPass;

/// C# `SwitchBoundsGuardPass`（`IStructuredResugaringPass`，非 `IControlFlowRewrite`）。
pub struct SwitchBoundsGuardPass;

impl IStructuredResugaringPass for SwitchBoundsGuardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl SwitchBoundsGuardPass {
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::rewrite_nested(block);
        }
        let mut output: Vec<StructuredStatement> =
            Vec::with_capacity(block_statements(block).len());
        for statement in block_statements(block).iter().map(Self::rewrite_nested) {
            if let Some((prefix, inner, suffix)) =
                SwitchGuardHoistPass::try_unwrap_bounds(&statement)
            {
                output.extend(prefix);
                output.push(inner);
                output.extend(suffix);
                continue;
            }

            output.push(statement);
        }

        StructuredStatementFactory::block(Self::drop_guards_repeating_default(output))
    }

    /// `if (x - 1 > 10) { F; return; } switch (x) { case 1: … default: F; return; }`：越界那一臂和 default 一模一样，所有 case 值都不满足守卫——
    /// 落到 default 就是一回事，源码只有那张 switch（`default` 处理未知值，clang 把表的越界检查提到前面、又把同一份尾巴抄给守卫）。
    fn drop_guards_repeating_default(
        statements: Vec<StructuredStatement>,
    ) -> Vec<StructuredStatement> {
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for index in 0..statements.len() {
            // 守卫和 switch 之间可以隔着各臂才赋值的局部的占位（条件不读它们）。
            let mut next = index + 1;
            let mut skipped_locals: HashSet<i32> = HashSet::new();
            while next < statements.len()
                && let Some(local_id) = default_placeholder_local(&statements[next])
            {
                skipped_locals.insert(local_id);
                next += 1;
            }

            if next < statements.len()
                && let StructuredStatement::If {
                    condition: guard_condition,
                    then: guard_then,
                    otherwise: None,
                    ..
                } = &statements[index]
                && let StructuredStatement::Switch {
                    selector: selection_selector,
                    cases: selection_cases,
                    default: selection_default,
                    ..
                } = &statements[next]
                && !block_statements(selection_default).is_empty()
                && !StructuredContinuation::can_complete_normally(guard_then)
                && !StructuredLabels::contains_label(guard_then)
                && !FreeJumps::of(guard_then).break_
                && (skipped_locals.is_empty()
                    || !SemanticExpressionWalk::all(Some(guard_condition))
                        .iter()
                        .any(|node| {
                            matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                                if skipped_locals.contains(id))
                        }))
                && StructuredDump::key(guard_then) == StructuredDump::key(selection_default)
                && Self::is_pure(guard_condition)
                && selection_cases.iter().all(|item| {
                    let StructuredStatement::SwitchCase { matches, .. } = item else {
                        return true;
                    };
                    matches.iter().all(|matched| {
                        SemanticConstants::try_int64(matched).is_some_and(|value| {
                            Self::evaluate(guard_condition, selection_selector, value) == Some(0)
                        })
                    })
                })
            {
                continue;
            }

            output.push(statements[index].clone());
        }

        output
    }

    /// 把 selector 当成 value 算这个式子（比较得 1 / 0）；有说不清的东西为 null。
    fn evaluate(
        expression: &SemanticExpression,
        selector: &SemanticExpression,
        value: i64,
    ) -> Option<i64> {
        if StructuralEquality::equal_expression(expression, selector) {
            return Some(value);
        }

        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => {
                let constant = SemanticConstants::try_int64(expression)?;
                Some(match Self::integer_parts(&expression.ty) {
                    Some((8, Signedness::Unsigned)) => constant as u8 as i64,
                    Some((8, Signedness::Signed)) => constant as i8 as i64,
                    Some((16, Signedness::Unsigned)) => constant as u16 as i64,
                    Some((16, Signedness::Signed)) => constant as i16 as i64,
                    Some((32, Signedness::Unsigned)) => constant as u32 as i64,
                    Some((32, Signedness::Signed)) => constant as i32 as i64,
                    Some((1, _)) => {
                        if constant != 0 {
                            1
                        } else {
                            0
                        }
                    }
                    _ => constant,
                })
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "zero_extend"
                        | "sign_extend"
                        | "truncate"
                        | "int_convert"
                        | "uint_convert"
                ) =>
            {
                let mut inner = Self::evaluate(operand, selector, value)?;
                if matches!(operator.as_ref(), "zero_extend" | "uint_convert") {
                    if let Some((width, _)) = Self::integer_parts(&operand.ty) {
                        inner = Self::narrow_unsigned(inner, width);
                    }
                } else if operator.as_ref() == "sign_extend" {
                    if let Some((width, _)) = Self::integer_parts(&operand.ty) {
                        inner = Self::narrow_signed(inner, width);
                    }
                }

                // 绝不可剥掉窄化转换（如 `(byte)x == 0` 对 x = 256 求值为真而非假），必须按目标整数位宽与符号精确截断/扩展。
                match Self::integer_parts(&expression.ty) {
                    Some((64, _)) => Some(inner),
                    Some((width, Signedness::Unsigned)) => {
                        Some(Self::narrow_unsigned(inner, width))
                    }
                    Some((width, Signedness::Signed)) => Some(Self::narrow_signed(inner, width)),
                    _ if matches!(operator.as_ref(), "zero_extend" | "sign_extend") => {
                        Some(inner)
                    }
                    _ => None,
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::evaluate(operand, selector, value).map(|truth| if truth == 0 { 1 } else { 0 })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let left_value = Self::evaluate(left, selector, value)?;
                let right_value = Self::evaluate(right, selector, value)?;

                let lt = Self::integer_parts(&left.ty);
                let rt = Self::integer_parts(&right.ty);
                let bt = Self::integer_parts(&expression.ty);
                let has_u_suffix = operator.ends_with('u');
                let op: &str = if has_u_suffix {
                    &operator[..operator.len() - 1]
                } else {
                    operator
                };
                let unsigned;
                let is32_bit;
                if has_u_suffix {
                    unsigned = true;
                    is32_bit = matches!(bt, Some((32, _)))
                        || (matches!(lt, Some((width, _)) if width <= 32)
                            && matches!(rt, Some((width, _)) if width <= 32));
                } else if (matches!(lt, Some((64, Signedness::Signed)))
                    && matches!(rt, Some((64, Signedness::Unsigned))))
                    || (matches!(rt, Some((64, Signedness::Signed)))
                        && matches!(lt, Some((64, Signedness::Unsigned))))
                {
                    return None;
                } else if matches!(lt, Some((64, Signedness::Unsigned)))
                    && matches!(rt, Some((width, Signedness::Signed)) if width < 64)
                {
                    if right_value < 0 {
                        return None;
                    }
                    unsigned = true;
                    is32_bit = false;
                } else if matches!(rt, Some((64, Signedness::Unsigned)))
                    && matches!(lt, Some((width, Signedness::Signed)) if width < 64)
                {
                    if left_value < 0 {
                        return None;
                    }
                    unsigned = true;
                    is32_bit = false;
                } else if (matches!(lt, Some((64, Signedness::Unsigned)))
                    && matches!(rt, Some((width, Signedness::Unsigned)) if width < 64))
                    || (matches!(rt, Some((64, Signedness::Unsigned)))
                        && matches!(lt, Some((width, Signedness::Unsigned)) if width < 64))
                {
                    unsigned = true;
                    is32_bit = false;
                } else if matches!(lt, Some((width, Signedness::Unsigned)) if width >= 32)
                    && matches!(rt, Some((width, Signedness::Unsigned)) if width >= 32)
                {
                    unsigned = true;
                    is32_bit = matches!(lt, Some((32, _))) && matches!(rt, Some((32, _)));
                } else if (matches!(lt, Some((32, Signedness::Unsigned)))
                    && matches!(rt, Some((width, _)) if width <= 32))
                    || (matches!(rt, Some((32, Signedness::Unsigned)))
                        && matches!(lt, Some((width, _)) if width <= 32))
                {
                    if matches!(op, "+" | "-")
                        && matches!(bt, Some((32, Signedness::Unsigned)))
                    {
                        unsigned = true;
                        is32_bit = true;
                    } else {
                        // uint vs int/byte/short promotes to signed 64-bit long in C#.
                        unsigned = false;
                        is32_bit = false;
                    }
                } else {
                    // Sub-32-bit unsigned types (byte/ushort) promote to signed int when compared/combined with signed int.
                    unsigned = false;
                    is32_bit = if matches!(op, "+" | "-") {
                        matches!(bt, Some((32, _)))
                            || (matches!(lt, Some((width, _)) if width <= 32)
                                && matches!(rt, Some((width, _)) if width <= 32))
                    } else {
                        lt.is_none_or(|(width, _)| width <= 32)
                            && rt.is_none_or(|(width, _)| width <= 32)
                    };
                }
                match op {
                    "+" => Some(if is32_bit {
                        if unsigned {
                            ((left_value as u32).wrapping_add(right_value as u32)) as i64
                        } else {
                            ((left_value as i32).wrapping_add(right_value as i32)) as i64
                        }
                    } else {
                        left_value.wrapping_add(right_value)
                    }),
                    "-" => Some(if is32_bit {
                        if unsigned {
                            ((left_value as u32).wrapping_sub(right_value as u32)) as i64
                        } else {
                            ((left_value as i32).wrapping_sub(right_value as i32)) as i64
                        }
                    } else {
                        left_value.wrapping_sub(right_value)
                    }),
                    ">" => Some(
                        (if unsigned {
                            if is32_bit {
                                (left_value as u32) > (right_value as u32)
                            } else {
                                (left_value as u64) > (right_value as u64)
                            }
                        } else if is32_bit {
                            (left_value as i32) > (right_value as i32)
                        } else {
                            left_value > right_value
                        }) as i64,
                    ),
                    ">=" => Some(
                        (if unsigned {
                            if is32_bit {
                                (left_value as u32) >= (right_value as u32)
                            } else {
                                (left_value as u64) >= (right_value as u64)
                            }
                        } else if is32_bit {
                            (left_value as i32) >= (right_value as i32)
                        } else {
                            left_value >= right_value
                        }) as i64,
                    ),
                    "<" => Some(
                        (if unsigned {
                            if is32_bit {
                                (left_value as u32) < (right_value as u32)
                            } else {
                                (left_value as u64) < (right_value as u64)
                            }
                        } else if is32_bit {
                            (left_value as i32) < (right_value as i32)
                        } else {
                            left_value < right_value
                        }) as i64,
                    ),
                    "<=" => Some(
                        (if unsigned {
                            if is32_bit {
                                (left_value as u32) <= (right_value as u32)
                            } else {
                                (left_value as u64) <= (right_value as u64)
                            }
                        } else if is32_bit {
                            (left_value as i32) <= (right_value as i32)
                        } else {
                            left_value <= right_value
                        }) as i64,
                    ),
                    "==" => Some(
                        (if is32_bit {
                            (left_value as u32) == (right_value as u32)
                        } else {
                            left_value == right_value
                        }) as i64,
                    ),
                    "!=" => Some(
                        (if is32_bit {
                            (left_value as u32) != (right_value as u32)
                        } else {
                            left_value != right_value
                        }) as i64,
                    ),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn integer_parts(ty: &TypeConstraint) -> Option<(i32, Signedness)> {
        match ty {
            TypeConstraint::Integer {
                width,
                signedness,
                ..
            } => Some((*width, *signedness)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width,
                    signedness,
                    ..
                } => Some((*width, *signedness)),
                _ => None,
            },
            _ => None,
        }
    }

    fn narrow_unsigned(value: i64, width: i32) -> i64 {
        match width {
            8 => value as u8 as i64,
            16 => value as u16 as i64,
            32 => value as u32 as i64,
            1 => {
                if value != 0 {
                    1
                } else {
                    0
                }
            }
            _ => value,
        }
    }

    fn narrow_signed(value: i64, width: i32) -> i64 {
        match width {
            8 => value as i8 as i64,
            16 => value as i16 as i64,
            32 => value as i32 as i64,
            1 => {
                if value != 0 {
                    1
                } else {
                    0
                }
            }
            _ => value,
        }
    }

    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => {
                !matches!(expression.ty, TypeConstraint::ManagedByRef { .. })
            }
            SemanticExpressionKind::Field {
                receiver,
                is_static,
                ..
            } => {
                !is_static
                    && (match receiver {
                        None => true,
                        Some(receiver) => Self::is_pure(receiver),
                    })
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "unbox"
                        | "unbox_any"
                        | "checked_cast"
                        | "box"
                        | "*"
                        | "deref"
                ) && (operator.as_ref() != "cast"
                    || matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    ))
                    && Self::is_pure(operand)
            }
            SemanticExpressionKind::Binary { operator, left, right }
                if matches!(
                    operator.as_ref(),
                    "/" | "%" | "/u" | "%u" | "div" | "rem" | "udiv" | "urem" | "sdiv"
                        | "srem" | "div.un" | "rem.un"
                ) =>
            {
                matches!(operator.as_ref(), "/" | "%" | "div" | "rem")
                    && matches!(expression.ty, TypeConstraint::Float { .. })
                    && Self::is_pure(left)
                    && Self::is_pure(right)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            SemanticExpressionKind::Call { receiver, .. } => {
                InlinedAccessorPurity::is_pure_load(expression)
                    && match receiver {
                        Some(receiver) => Self::is_pure(receiver),
                        None => false,
                    }
            }
            _ => false,
        }
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: collection.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: initializer.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default)),
                evidence: evidence.clone(),
            },
            // C# 此趟对 Try 只重写 Body 与 Handler（不碰 Catches / Finally），逐字照抄。
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn default_placeholder_local(statement: &StructuredStatement) -> Option<i32> {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return None;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return None;
    };
    let is_placeholder = matches!(
        &value.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty()
    );
    is_placeholder.then_some(*id)
}
