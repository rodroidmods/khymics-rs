//! Port of `Khymics.Decompiler/Structuring/StructuredEquality.cs` (329 lines):
//! 结构化语句的浅层相等。只用于认出「同一份前缀被留在两处」，
//! 不依赖 Unity / metadata / 脚本名字。
//!
//! C# `internal static class StructuredEquality` 的静态面在此以
//! `pub struct StructuredEquality` + 关联函数镜像（公开面逐字对应 C# 的
//! `public static` 成员；C# 的私有成员仍为私有）。既有各趟本地的
//! `StructuredEqualityLocal` 镜像暂不删除，待 lead 改接线后归位。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticConversions, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;

/// C# `StructuredEquality`（internal static）。
pub struct StructuredEquality;

impl StructuredEquality {
    pub fn is_prefix(prefix: &[StructuredStatement], full: &[StructuredStatement]) -> bool {
        if prefix.is_empty() || prefix.len() > full.len() {
            return false;
        }

        for index in 0..prefix.len() {
            if !Self::same_statement(&prefix[index], &full[index]) {
                return false;
            }
        }

        true
    }

    pub fn is_suffix(suffix: &[StructuredStatement], full: &[StructuredStatement]) -> bool {
        if suffix.is_empty() || suffix.len() > full.len() {
            return false;
        }

        let offset = full.len() - suffix.len();
        for index in 0..suffix.len() {
            if !Self::same_statement(&suffix[index], &full[offset + index]) {
                return false;
            }
        }

        true
    }

    pub fn is_infix(needle: &[StructuredStatement], haystack: &[StructuredStatement]) -> bool {
        if needle.is_empty() || needle.len() > haystack.len() {
            return false;
        }

        for start in 0..=(haystack.len() - needle.len()) {
            let mut matched = true;
            for index in 0..needle.len() {
                if !Self::same_statement(&needle[index], &haystack[start + index]) {
                    matched = false;
                    break;
                }
            }

            if matched {
                return true;
            }
        }

        false
    }

    /// 针在 haystack 顶层或嵌套 If/Block 里连续出现。用来认「case 体是共享收尾的切片」。
    pub fn contains_slice(slice: &[StructuredStatement], tree: &[StructuredStatement]) -> bool {
        if Self::is_infix(slice, &Self::visible(tree)) {
            return true;
        }

        for statement in tree {
            if Self::contains_slice_nested(slice, statement) {
                return true;
            }
        }

        false
    }

    pub fn same_inverted(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        Self::same_expression(Some(left), Some(&StructuredStatementFactory::negate(right)))
            || Self::same_expression(Some(&StructuredStatementFactory::negate(left)), Some(right))
    }

    pub fn same(left: Option<&SemanticExpression>, right: Option<&SemanticExpression>) -> bool {
        Self::same_expression(left, right)
    }

    fn contains_slice_nested(
        slice: &[StructuredStatement],
        statement: &StructuredStatement,
    ) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                Self::contains_slice(slice, statements)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_slice(slice, Self::statements_of(then))
                    || otherwise.as_ref().is_some_and(|otherwise| {
                        Self::contains_slice(slice, Self::statements_of(otherwise))
                    })
            }
            _ => false,
        }
    }

    fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
        match statement {
            StructuredStatement::Block { statements, .. } => statements,
            _ => &[],
        }
    }

    fn visible(statements: &[StructuredStatement]) -> Vec<StructuredStatement> {
        let mut visible: Vec<StructuredStatement> = Vec::new();
        for statement in statements {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            visible.push(statement.clone());
        }

        visible
    }

    pub fn common_suffix_length(
        left: &[StructuredStatement],
        right: &[StructuredStatement],
    ) -> usize {
        let mut length: usize = 0;
        let limit = left.len().min(right.len());
        while length < limit
            && Self::same_statement(
                &left[left.len() - 1 - length],
                &right[right.len() - 1 - length],
            )
        {
            length += 1;
        }

        length
    }

    pub fn same_statement(left: &StructuredStatement, right: &StructuredStatement) -> bool {
        match (left, right) {
            (
                StructuredStatement::Semantic { statement: a, .. },
                StructuredStatement::Semantic { statement: b, .. },
            ) => Self::same_semantic(a, b),
            (
                StructuredStatement::Goto {
                    target_label: a, ..
                },
                StructuredStatement::Goto {
                    target_label: b, ..
                },
            ) => a == b,
            (
                StructuredStatement::GotoCase { case_value: a, .. },
                StructuredStatement::GotoCase { case_value: b, .. },
            ) => Self::same_optional_expression(a.as_ref(), b.as_ref()),
            (StructuredStatement::Break { .. }, StructuredStatement::Break { .. }) => true,
            (StructuredStatement::Continue { .. }, StructuredStatement::Continue { .. }) => true,
            (
                StructuredStatement::Block { statements: a, .. },
                StructuredStatement::Block { statements: b, .. },
            ) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| Self::same_statement(x, y))
            }
            (
                StructuredStatement::If {
                    condition: a_condition,
                    then: a_then,
                    otherwise: a_else,
                    ..
                },
                StructuredStatement::If {
                    condition: b_condition,
                    then: b_then,
                    otherwise: b_else,
                    ..
                },
            ) => {
                Self::same_expression(Some(a_condition), Some(b_condition))
                    && Self::same_statement(a_then, b_then)
                    && match (a_else, b_else) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_statement(x, y),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    pub fn same_semantic(left: &SemanticStatement, right: &SemanticStatement) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticStatementKind::Assign {
                    target: a_target,
                    value: a_value,
                },
                SemanticStatementKind::Assign {
                    target: b_target,
                    value: b_value,
                },
            ) => {
                Self::same_expression(Some(a_target), Some(b_target))
                    && Self::same_expression(Some(a_value), Some(b_value))
            }
            (
                SemanticStatementKind::Expression { value: a },
                SemanticStatementKind::Expression { value: b },
            ) => Self::same_expression(Some(a), Some(b)),
            (
                SemanticStatementKind::StoreIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    access_width: a_width,
                    ..
                },
                SemanticStatementKind::StoreIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    access_width: b_width,
                    ..
                },
            ) => {
                a_name == b_name
                    && Self::same_width(*a_width, *b_width)
                    && Self::same_expressions(a_args, b_args)
            }
            (
                SemanticStatementKind::Return { value: a },
                SemanticStatementKind::Return { value: b },
            ) => Self::same_optional_expression(a.as_ref(), b.as_ref()),
            (
                SemanticStatementKind::Throw {
                    value: a_value,
                    runtime_raised: a_raised,
                    is_rethrow: a_rethrow,
                },
                SemanticStatementKind::Throw {
                    value: b_value,
                    runtime_raised: b_raised,
                    is_rethrow: b_rethrow,
                },
            ) => {
                a_rethrow == b_rethrow
                    && a_raised == b_raised
                    && Self::same_expression(Some(a_value), Some(b_value))
            }
            (
                SemanticStatementKind::MemoryFence { .. },
                SemanticStatementKind::MemoryFence { .. },
            ) => true,
            _ => false,
        }
    }

    pub fn same_expressions(left: &[SemanticExpression], right: &[SemanticExpression]) -> bool {
        if left.len() != right.len() {
            return false;
        }

        for index in 0..left.len() {
            if !Self::same_expression(Some(&left[index]), Some(&right[index])) {
                return false;
            }
        }

        true
    }

    /// 访存宽度（字节）：两边都记着的才比，0 是不知道。4 字节的写与 8 字节的写不是同一句。
    pub fn same_width(left: i32, right: i32) -> bool {
        left == 0 || right == 0 || left == right
    }

    pub fn same_optional_expression(
        left: Option<&Arc<SemanticExpression>>,
        right: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(a), Some(b)) => Self::same_expression(Some(a), Some(b)),
            _ => false,
        }
    }

    pub fn same_expression(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        let (Some(left), Some(right)) = (left, right) else {
            return left.is_none() && right.is_none();
        };
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => Self::same_constant(a, b),
            // 只认 SSA 编号。ARM 会把 x0 先后交给 as IList 和 as IDictionary，
            // 名字相同不是同一个值。隐藏 MethodInfo 的不同编号由各趟跳过，不在这里并。
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            // 实例字段连接收者一起比：a.Count 与 b.Count 不是同一个值（只比字段键时，NullCoalesceAssign 之类会把
            // `if (a.f == null) b.f = v;` 认成 `a.f ??= v`）。
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: a_static,
                    receiver: a_receiver,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: b_static,
                    receiver: b_receiver,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && Self::same_optional_expression(a_receiver.as_ref(), b_receiver.as_ref())
            }
            (
                SemanticExpressionKind::Binary {
                    operator: a_op,
                    left: a_left,
                    right: a_right,
                },
                SemanticExpressionKind::Binary {
                    operator: b_op,
                    left: b_left,
                    right: b_right,
                },
            ) => {
                a_op == b_op
                    && Self::same_expression(Some(a_left), Some(b_left))
                    && Self::same_expression(Some(a_right), Some(b_right))
            }
            // 转换的目标是运算的一部分（见 SemanticConversions）：以前只有 as / cast 比，而且是连证据一起比的记录相等——
            // 两处各自降层出来的同一个转换证据不同，比不上；截断 / 扩展 / 浮点转换的宽度又完全不比。
            (
                SemanticExpressionKind::Unary {
                    operator: a_op,
                    operand: a_operand,
                },
                SemanticExpressionKind::Unary {
                    operator: b_op,
                    operand: b_operand,
                },
            ) => {
                a_op == b_op
                    && (!SemanticConversions::is_conversion(a_op)
                        || SemanticConversions::same_target(Some(&left.ty), Some(&right.ty)))
                    && Self::same_expression(Some(a_operand), Some(b_operand))
            }
            (
                SemanticExpressionKind::Call {
                    display_name: a_name,
                    dispatch: a_dispatch,
                    method: a_method,
                    receiver: a_receiver,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: b_name,
                    dispatch: b_dispatch,
                    method: b_method,
                    receiver: b_receiver,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_name == b_name
                    && a_dispatch == b_dispatch
                    && a_method == b_method
                    && Self::same_optional_expression(a_receiver.as_ref(), b_receiver.as_ref())
                    && Self::same_expressions(a_args, b_args)
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: a_array,
                    index: a_index,
                    second: a_second,
                    extra_indices: a_extra,
                },
                SemanticExpressionKind::ArrayElement {
                    array: b_array,
                    index: b_index,
                    second: b_second,
                    extra_indices: b_extra,
                },
            ) => {
                Self::same_expression(Some(a_array), Some(b_array))
                    && Self::same_expression(Some(a_index), Some(b_index))
                    && Self::same_optional_expression(a_second.as_ref(), b_second.as_ref())
                    && Self::same_expressions(a_extra, b_extra)
            }
            (
                SemanticExpressionKind::NewObject {
                    object_type: a_type,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::NewObject {
                    object_type: b_type,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_type == b_type
                    && left.same_initializer_form(right)
                    && Self::same_expressions(a_args, b_args)
            }
            (
                SemanticExpressionKind::NewArray {
                    element_type: a_type,
                    length: a_length,
                    extra_lengths: a_extra,
                    elements: a_elements,
                    raw_byte_elements: a_raw,
                },
                SemanticExpressionKind::NewArray {
                    element_type: b_type,
                    length: b_length,
                    extra_lengths: b_extra,
                    elements: b_elements,
                    raw_byte_elements: b_raw,
                },
            ) => {
                a_type == b_type
                    && Self::same_expression(Some(a_length), Some(b_length))
                    && Self::same_expressions(a_extra, b_extra)
                    && Self::same_expressions(a_elements, b_elements)
                    && Self::same_bytes(a_raw, b_raw)
            }
            (
                SemanticExpressionKind::Dereference { pointer: a },
                SemanticExpressionKind::Dereference { pointer: b },
            ) => {
                Self::same_expression(Some(a), Some(b))
                    && SemanticConversions::same_target(Some(&left.ty), Some(&right.ty))
            }
            (
                SemanticExpressionKind::AddressOf { target: a },
                SemanticExpressionKind::AddressOf { target: b },
            ) => Self::same_expression(Some(a), Some(b)),
            (
                SemanticExpressionKind::StackAlloc {
                    element_type: a_type,
                    count: a_count,
                },
                SemanticExpressionKind::StackAlloc {
                    element_type: b_type,
                    count: b_count,
                },
            ) => a_type == b_type && Self::same_expression(Some(a_count), Some(b_count)),
            (SemanticExpressionKind::Lambda { .. }, SemanticExpressionKind::Lambda { .. }) => {
                std::ptr::eq(left, right)
            }
            (
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: a_name,
                    arguments: a_args,
                    access_width: a_width,
                    ..
                },
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: b_name,
                    arguments: b_args,
                    access_width: b_width,
                    ..
                },
            ) => {
                a_name == b_name
                    && Self::same_width(*a_width, *b_width)
                    && (&**a_name != "Default"
                        || SemanticConversions::same_target(Some(&left.ty), Some(&right.ty)))
                    && Self::same_expressions(a_args, b_args)
            }
            (
                SemanticExpressionKind::Await { expression: a },
                SemanticExpressionKind::Await { expression: b },
            ) => Self::same_expression(Some(a), Some(b)),
            (
                SemanticExpressionKind::Unknown {
                    reason: a_reason,
                    address: a_address,
                },
                SemanticExpressionKind::Unknown {
                    reason: b_reason,
                    address: b_address,
                },
            ) => a_reason == b_reason && a_address == b_address,
            _ => false,
        }
    }

    pub fn same_constant(left: &ConstValue, right: &ConstValue) -> bool {
        match (left, right) {
            (ConstValue::F32(a), ConstValue::F32(b)) => a.to_bits() == b.to_bits(),
            (ConstValue::F64(a), ConstValue::F64(b)) => a.to_bits() == b.to_bits(),
            _ => left == right,
        }
    }

    pub fn same_bytes(left: &[u8], right: &[u8]) -> bool {
        if left.is_empty() && right.is_empty() {
            return true;
        }

        if left.is_empty() || right.is_empty() || left.len() != right.len() {
            return false;
        }

        left == right
    }
}
