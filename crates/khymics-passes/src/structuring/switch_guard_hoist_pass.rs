//! Port of `Khymics.Decompiler/Structuring/SwitchGuardHoistPass.cs` (453 lines):
//! 把「上界守卫 + 跳进 switch」收成先 switch、后汇合。
//!
//! clang 稠密 jump table 是 `cmp idx, #N; b.hi default; br table`。
//! 归约常先发出 `if (idx <= N) goto L; 汇合; L: switch`——守卫的假臂
//! 其实是表后的共享收尾，真源码没有这层 if，也没有跳到 switch 的 goto。
//! 标签只被这一处 goto 引用时，把 switch 提到汇合前面，守卫即可删掉。
//! 另一常见形状是守卫已经包住表：`if (idx <= N) { switch(idx); }`。
//! 所有 case 常量都落在上界内时拆掉这层 if——越界走 default，和 `b.hi` 一样。
//!
//! 判据是 AST 形状，跟 Unity / metadata / 脚本无关。
//!
//! NOTE(port): C# 的引用身份比较（`ReferenceEquals(statement, selection)`，
//! `TryUnwrapBounds` 里 try 体是否只剩被选中的 switch）在 Rust 值语义下以
//! 结构相等（`PartialEq`）代之；被选中的 switch 在 try 体里出现即命中，
//! 与引用相等在「同体同值至多一份」时等价，重复同值语句时偏保守误判的风险
//! 见报告。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, Signedness,
    TypeConstraint,
};

use crate::semantics::integer_width_masks::IntegerWidthMasks;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `SwitchGuardHoistPass`（`IControlFlowRewrite`）。
pub struct SwitchGuardHoistPass;

impl IStructuredResugaringPass for SwitchGuardHoistPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut counts: HashMap<Arc<str>, i32> = HashMap::new();
        Self::collect_goto_counts(&body, &mut counts);
        Box::new(Self::rewrite_block(&body, &counts))
    }
}

impl IControlFlowRewrite for SwitchGuardHoistPass {}

impl SwitchGuardHoistPass {
    fn rewrite_block(
        block: &StructuredStatement,
        counts: &HashMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        let statements = block_statements(block);
        if !matches!(block, StructuredStatement::Block { .. }) {
            return Self::rewrite_nested(block, counts);
        }
        let nested: Vec<StructuredStatement> = statements
            .iter()
            .map(|item| Self::rewrite_nested(item, counts))
            .collect();
        let mut skip: HashSet<usize> = HashSet::new();
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(nested.len());
        for index in 0..nested.len() {
            if skip.contains(&index) {
                continue;
            }

            if let Some((selection, label_index, switch_index)) =
                Self::try_hoist(&nested, index, counts)
            {
                output.push(selection);
                skip.insert(label_index);
                skip.insert(switch_index);
                continue;
            }

            output.push(nested[index].clone());
        }

        StructuredStatementFactory::block(output)
    }

    fn try_hoist(
        statements: &[StructuredStatement],
        index: usize,
        counts: &HashMap<Arc<str>, i32>,
    ) -> Option<(StructuredStatement, usize, usize)> {
        let StructuredStatement::If {
            condition: guard_condition,
            then: guard_then,
            otherwise: None,
            ..
        } = &statements[index]
        else {
            return None;
        };
        let then_statements = block_statements(guard_then);
        if then_statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Goto {
            target_label: jump_target,
            ..
        } = &then_statements[0]
        else {
            return None;
        };

        if counts.get(jump_target.as_ref()).copied().unwrap_or(0) != 1 {
            return None;
        }

        let mut cursor = index + 1;
        while cursor + 1 < statements.len() {
            // C#: for (cursor = index + 1; cursor < statements.Count - 1; cursor++)
            let StructuredStatement::Label { name, .. } = &statements[cursor] else {
                cursor += 1;
                continue;
            };
            if name != jump_target {
                cursor += 1;
                continue;
            }

            let StructuredStatement::Switch {
                selector: found_selector,
                default: found_default,
                ..
            } = &statements[cursor + 1]
            else {
                return None;
            };
            let found = statements[cursor + 1].clone();

            // 守卫条件必须无副作用且与 switch 选择子相关，且 default 为空（避免把无关 `if (userFlag) goto L; SideEffect(); L: switch(x)` 错提前）。
            if Self::contains_side_effect_or_call(guard_condition)
                || !Self::mentions_selector(guard_condition, found_selector)
                || !block_statements(found_default)
                    .iter()
                    .all(Self::is_empty_step)
            {
                return None;
            }

            return Some((found, cursor, cursor + 1));
        }

        None
    }

    fn contains_side_effect_or_call(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Dereference { .. } => true,
                SemanticExpressionKind::Unary { operator, .. } => matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                        | "box"
                ),
                SemanticExpressionKind::Binary { operator, .. } => {
                    matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv")
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
                _ => false,
            })
    }

    fn contains_potentially_throwing(expression: &SemanticExpression) -> bool {
        if Self::contains_side_effect_or_call(expression) {
            return true;
        }
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::ArrayElement { .. } => true,
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver,
                    ..
                } => match receiver {
                    // C# 模式 `Receiver: not Parameter { Index: -1 } and not { Type: ManagedValue }`：
                    // 无接收者（null）不匹配任一子模式，故 `not` 皆真。
                    None => true,
                    Some(receiver) => {
                        !matches!(
                            &receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        ) && !matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    }
                },
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => true,
                _ => false,
            })
    }

    fn mentions_selector(condition: &SemanticExpression, selector: &SemanticExpression) -> bool {
        let stripped = IntegerWidthMasks::peel_widening(&Arc::new(selector.clone()));
        SemanticExpressionWalk::all(Some(&Arc::new(condition.clone())))
            .iter()
            .any(|node| {
                StructuralEquality::equal_expression(
                    &IntegerWidthMasks::peel_widening(node),
                    &stripped,
                )
            })
    }

    /// <c>if (selector ⋈ N) { switch(selector) }</c>（或包着它的 <c>try { switch } catch</c>）且每个 case
    /// 常量都满足 ⋈ N 时，拆掉 if。越界值不会命中任何 case，只会走 default——default 为空、if 里没有别的语句时，
    /// 和原来越界跳过整段是一回事。这是值域推理，不是控制流形状的改写，由 `SwitchBoundsGuardPass` 调用
    /// （放在受闸门核对的这一趟里时，闸门按路径看不出守卫多余，总把它撤回）。
    ///
    /// C# 双 out 参数落为返回值三元组 `(prefix, inner, suffix)`。
    pub(crate) fn try_unwrap_bounds(
        statement: &StructuredStatement,
    ) -> Option<(
        Vec<StructuredStatement>,
        StructuredStatement,
        Vec<StructuredStatement>,
    )> {
        let StructuredStatement::If {
            condition: guard_condition,
            then,
            otherwise: None,
            ..
        } = statement
        else {
            return None;
        };

        let then_statements = block_statements(then);
        let mut switch_index: Option<usize> = None;
        let mut selection: Option<StructuredStatement> = None;
        let mut wrapper: Option<StructuredStatement> = None;
        for (index, item) in then_statements.iter().enumerate() {
            if matches!(item, StructuredStatement::Switch { .. }) {
                switch_index = Some(index);
                selection = Some(item.clone());
                wrapper = Some(item.clone());
                break;
            }

            // jump table 上界 if 常包住整个 try { switch } catch。
            // 越界走 default，和 b.hi 一样，这层 if 不是源码。
            if let StructuredStatement::Try { body, .. } = item
                && let Some(nested) = Self::find_switch(body)
            {
                switch_index = Some(index);
                selection = Some(nested);
                wrapper = Some(item.clone());
                break;
            }
        }

        let switch_index = switch_index?;
        let selection = selection?;
        let wrapper = wrapper?;
        let StructuredStatement::Switch {
            selector: selection_selector,
            default: selection_default,
            ..
        } = &selection
        else {
            return None;
        };
        let (operator, threshold, unsigned) =
            Self::try_bound_on_selector(guard_condition, selection_selector)?;
        if !Self::cases_fit_bound(&selection, &operator, threshold, unsigned)
            || !block_statements(selection_default)
                .iter()
                .all(Self::is_empty_step)
            || !then_statements
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != switch_index)
                .all(|(_, item)| StructuredContinuation::is_invisible(item))
        {
            return None;
        }
        // C# 末项：`wrapper is Try { Body: guardedBody } && (…)`（&& 先于 || 结合）。
        if let StructuredStatement::Try {
            body: guarded_body, ..
        } = &wrapper
        {
            let guarded_statements = block_statements(guarded_body);
            if !guarded_statements
                .iter()
                .all(|item| item == &selection || StructuredContinuation::is_invisible(item))
                // 不可把可能抛异常的 selector / 守卫条件移入 try 块内部，否则 catch 会错误拦截原本在 try 之前抛出的异常！
                || Self::contains_potentially_throwing(selection_selector)
                || Self::contains_potentially_throwing(guard_condition)
            {
                return None;
            }
        }

        let prefix = then_statements[..switch_index].to_vec();
        let suffix = then_statements[switch_index + 1..].to_vec();
        Some((prefix, wrapper, suffix))
    }

    /// 越界值走进 default 什么也不做：只有 break 与不可见语句。
    fn is_empty_step(statement: &StructuredStatement) -> bool {
        matches!(statement, StructuredStatement::Break { .. })
            || StructuredContinuation::is_invisible(statement)
    }

    fn find_switch(block: &StructuredStatement) -> Option<StructuredStatement> {
        for statement in block_statements(block).iter() {
            if matches!(statement, StructuredStatement::Switch { .. }) {
                return Some(statement.clone());
            }
        }

        None
    }

    fn try_bound_on_selector(
        condition: &SemanticExpression,
        selector: &SemanticExpression,
    ) -> Option<(String, i64, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let bound = Self::read_constant(right)?;
        if !Self::same_selector(left, selector) {
            return None;
        }

        let unsigned = matches!(operator.as_ref(), "ls" | "lo" | "cc" | "hs" | "cs" | "hi")
            || matches!(
                left.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
            || matches!(
                right.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
        if !matches!(
            operator.as_ref(),
            "<=" | "le"
                | "ls"
                | "<"
                | "lt"
                | "lo"
                | "cc"
                | ">="
                | "ge"
                | "hs"
                | "cs"
                | ">"
                | "gt"
                | "hi"
        ) {
            return None;
        }
        Some((operator.to_string(), bound, unsigned))
    }

    fn cases_fit_bound(
        selection: &StructuredStatement,
        operator: &str,
        threshold: i64,
        unsigned: bool,
    ) -> bool {
        let StructuredStatement::Switch { cases, .. } = selection else {
            return true;
        };
        for item in cases.iter() {
            let StructuredStatement::SwitchCase { matches, .. } = item else {
                continue;
            };
            for matched in matches.iter() {
                let Some(value) = Self::read_constant(matched) else {
                    return false;
                };
                if !Self::in_range(value, operator, threshold, unsigned) {
                    return false;
                }
            }
        }

        true
    }

    fn in_range(value: i64, operator: &str, threshold: i64, unsigned: bool) -> bool {
        match operator {
            "<=" | "le" | "ls" => {
                if unsigned {
                    (value as u64) <= (threshold as u64)
                } else {
                    value <= threshold
                }
            }
            "<" | "lt" | "lo" | "cc" => {
                if unsigned {
                    (value as u64) < (threshold as u64)
                } else {
                    value < threshold
                }
            }
            ">=" | "ge" | "hs" | "cs" => {
                if unsigned {
                    (value as u64) >= (threshold as u64)
                } else {
                    value >= threshold
                }
            }
            ">" | "gt" | "hi" => {
                if unsigned {
                    (value as u64) > (threshold as u64)
                } else {
                    value > threshold
                }
            }
            _ => false,
        }
    }

    fn same_selector(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let first = Self::peel(left);
        let second = Self::peel(right);
        match (&first.kind, &second.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    is_static: first_static,
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    is_static: second_static,
                },
            ) => {
                first_key == second_key
                    && first_static == second_static
                    && match (first_receiver, second_receiver) {
                        (None, None) => true,
                        (Some(left_receiver), Some(right_receiver)) => {
                            Self::same_selector(left_receiver, right_receiver)
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// 仅剥离无损扩展（零/符号扩展与枚举 .value__），绝不剥离截断转换（如 `(byte)x`），
    /// 否则 `if (x <= 2) switch ((byte)x)` 拆掉守卫后 `x = 257` 会误命中 `case 1:`。
    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "zero_extend"
                        | "sign_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "truncate"
                ) && !Self::is_narrowing(&expression.ty, &operand.ty) =>
            {
                Self::peel(operand)
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "abi.return_cast"
            ) && arguments.len() == 1
                && !Self::is_narrowing(&expression.ty, &arguments[0].ty) =>
            {
                Self::peel(&arguments[0])
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } if key.name.as_ref() == "value__" => Self::peel(receiver),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "int_convert" | "uint_convert" | "abi.return_cast"
            ) && arguments.len() == 1
                && !Self::is_narrowing(&expression.ty, &arguments[0].ty) =>
            {
                Self::peel(&arguments[0])
            }
            _ => expression.clone(),
        }
    }

    fn is_narrowing(target: &TypeConstraint, source: &TypeConstraint) -> bool {
        if matches!(
            target,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            return false;
        }

        if let TypeConstraint::Integer { width: dst, .. } = target
            && *dst > 0
        {
            if let TypeConstraint::Integer { width: src, .. } = source
                && *src > 0
            {
                return *dst < *src;
            }

            if matches!(source, TypeConstraint::Enum { .. }) {
                return *dst < 32;
            }

            if matches!(source, TypeConstraint::Unknown { .. }) {
                return *dst < 64;
            }
        }

        false
    }

    fn read_constant(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::U8(value) => Some(*value as i64),
            ConstValue::I8(value) => Some(*value as i64),
            ConstValue::I16(value) => Some(*value as i64),
            ConstValue::U16(value) => Some(*value as i64),
            ConstValue::I32(value) => Some(*value as i64),
            ConstValue::U32(value) => Some(*value as i64),
            ConstValue::I64(value) => Some(*value),
            ConstValue::U64(value) if *value <= i64::MAX as u64 => Some(*value as i64),
            _ => None,
        }
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        counts: &HashMap<Arc<str>, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, counts),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, counts)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, counts))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, counts)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, counts)),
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
                body: Box::new(Self::rewrite_block(body, counts)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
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
                                body: Box::new(Self::rewrite_block(body, counts)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, counts)),
                evidence: evidence.clone(),
            },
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
                body: Box::new(Self::rewrite_block(body, counts)),
                handler: Box::new(Self::rewrite_block(handler, counts)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(Self::rewrite_block(&clause.body, counts)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|finally_block| Box::new(Self::rewrite_block(finally_block, counts))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn collect_goto_counts(statement: &StructuredStatement, counts: &mut HashMap<Arc<str>, i32>) {
        if let StructuredStatement::Goto { target_label, .. } = statement {
            *counts.entry(target_label.clone()).or_insert(0) += 1;
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for child in statements.iter() {
                Self::collect_goto_counts(child, counts);
            }

            return;
        }

        for child in StructuredBlocks::children(statement) {
            Self::collect_goto_counts(&child, counts);
        }
    }
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}
