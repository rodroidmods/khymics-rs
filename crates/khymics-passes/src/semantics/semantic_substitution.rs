//! Port of `Khymics.Decompiler/Semantics/SemanticSubstitution.cs`.
//!
//! 「把定义代入使用点」这件事的公共部分：怎么数使用次数，以及怎么只在求值序的最前面替换。
//!
//! NOTE(port): C# 的 `CountUses`/`TryLeftmost` 重载在 Rust 收成
//! `count_uses_statement`/`count_uses_expression` 与
//! `try_leftmost_statement`/`try_leftmost_expression`（返回 `Option`，即 C# 的
//! `bool + out` 形状）。Lambda 的 `structured_body` 分支按 C# `StructuredBody`
//! 处理（`StructuredExpressionWalk::All` / 结构化体写检查）。
//! `StructuredLocalWrites` 在 `structuring/structured_local_writes.rs` 另有移植，
//! 这里的本地镜像承担语义层调用面（见文件尾）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ByRefDirection, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, StructuredExpressionWalk,
    TypeConstraint,
};

use super::by_ref_field_address_folding::ByRefFieldAddressFolding;
use super::frame_variable_recovery::FrameVariableRecovery;
use super::indirect_result_abi::IndirectResultAbi;
use super::inlined_accessors::InlinedAccessorPurity;
use super::known_pure_calls::KnownPureCalls;
use super::managed_aliasing::ManagedAliasing;
use super::register_lanes::{INSERT as REGISTER_LANES_INSERT, LOAD as REGISTER_LANES_LOAD};
use super::semantic_constants::SemanticConstants;

pub struct SemanticSubstitution;

impl SemanticSubstitution {
    /// 仅当 `local_id` 之前求值的部分没有副作用时替换它。C# 的求值序自左向右。
    pub fn try_leftmost_statement(
        statement: &SemanticStatement,
        local_id: i32,
        value: &Arc<SemanticExpression>,
        pure_value_construction: bool,
    ) -> Option<SemanticStatement> {
        let mut walker = LeftmostWalker::new(local_id, value.clone(), pure_value_construction);
        let rewritten = match &statement.kind {
            SemanticStatementKind::Assign {
                target,
                value: assigned,
            } => Some(Self::rewrite_assign(
                statement,
                target,
                assigned,
                &mut walker,
                local_id,
            )),
            SemanticStatementKind::Expression { value: inner } => {
                let visited = walker.visit(inner);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: visited },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Return { value: Some(inner) } => {
                let visited = walker.visit(inner);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(visited),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Throw {
                value: inner,
                runtime_raised,
                is_rethrow,
            } => {
                let visited = walker.visit(inner);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Throw {
                        value: visited,
                        runtime_raised: *runtime_raised,
                        is_rethrow: *is_rethrow,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let visited = walker.visit(condition);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: visited,
                        true_block: *true_block,
                        false_block: *false_block,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::IndirectBranch { target } => {
                let visited = walker.visit(target);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::IndirectBranch { target: visited },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let visited = walker.visit_all(arguments);
                Some(SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: visited,
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            _ => None,
        };

        if !walker.done {
            return None;
        }
        rewritten.or_else(|| Some(statement.clone()))
    }

    pub fn try_leftmost_expression(
        expression: &Arc<SemanticExpression>,
        local_id: i32,
        value: &Arc<SemanticExpression>,
        pure_value_construction: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let mut walker = LeftmostWalker::new(local_id, value.clone(), pure_value_construction);
        let folded = walker.visit(expression);
        if walker.done { Some(folded) } else { None }
    }

    /// C# 简单赋值先求值左边的寻址，再求值右边。单纯局部目标没有寻址，只看右值。
    fn rewrite_assign(
        statement: &SemanticStatement,
        target: &Arc<SemanticExpression>,
        assigned: &Arc<SemanticExpression>,
        walker: &mut LeftmostWalker,
        local_id: i32,
    ) -> SemanticStatement {
        let kind = if Self::reads_local(assigned, local_id) {
            let new_target = walker.visit_target_address(target);
            let new_value = walker.visit(assigned);
            SemanticStatementKind::Assign {
                target: new_target,
                value: new_value,
            }
        } else if matches!(target.kind, SemanticExpressionKind::Local { .. })
            || (matches!(target.kind, SemanticExpressionKind::Field { .. })
                && walker.is_default_value())
        {
            statement.kind.clone()
        } else {
            let new_target = walker.visit(target);
            SemanticStatementKind::Assign {
                target: new_target,
                value: assigned.clone(),
            }
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    fn reads_local(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        Self::count_uses_expression(expression, &mut uses);
        uses.get(&local_id).copied().unwrap_or(0) > 0
    }

    /// 局部被读到的次数。赋值目标是写，不算使用。
    pub fn count_uses_statement(statement: &SemanticStatement, uses: &mut IndexMap<i32, i32>) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::count_uses_expression(value, uses);
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Self::count_uses_expression(target, uses);
                }
            }
            _ => {
                for expression in Self::operands(statement) {
                    Self::count_uses_expression(&expression, uses);
                }
            }
        }
    }

    pub fn count_uses_expression(
        expression: &Arc<SemanticExpression>,
        uses: &mut IndexMap<i32, i32>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                *uses.entry(*id).or_insert(0) += 1;
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::count_uses_expression(left, uses);
                Self::count_uses_expression(right, uses);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::count_uses_expression(operand, uses);
            }
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::count_uses_expression(receiver, uses);
                }
                if let Some(call_return) = structure_return {
                    Self::count_uses_expression(call_return, uses);
                }
                if let Some(hidden) = hidden_method_info {
                    Self::count_uses_expression(hidden, uses);
                }
                for argument in arguments.iter() {
                    Self::count_uses_expression(&Arc::new(argument.clone()), uses);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::count_uses_expression(receiver, uses);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::count_uses_expression(array, uses);
                Self::count_uses_expression(index, uses);
                if let Some(second) = second {
                    Self::count_uses_expression(second, uses);
                }
                for extra in extra_indices.iter() {
                    Self::count_uses_expression(&Arc::new(extra.clone()), uses);
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                Self::count_uses_expression(pointer, uses);
            }
            SemanticExpressionKind::AddressOf { target } => {
                Self::count_uses_expression(target, uses);
            }
            SemanticExpressionKind::StackAlloc { count, .. } => {
                Self::count_uses_expression(count, uses);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::count_uses_expression(&Arc::new(argument.clone()), uses);
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                // 多维的其余长度与初始化器 `new T[] { e0, … }` 的元素都是读。
                Self::count_uses_expression(length, uses);
                for extra in extra_lengths.iter() {
                    Self::count_uses_expression(&Arc::new(extra.clone()), uses);
                }
                for element in elements.iter() {
                    Self::count_uses_expression(&Arc::new(element.clone()), uses);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                structure_return,
                arguments,
                float_registers,
                ..
            } => {
                if let Some(intrinsic_return) = structure_return {
                    Self::count_uses_expression(intrinsic_return, uses);
                }
                for argument in arguments.iter() {
                    Self::count_uses_expression(&Arc::new(argument.clone()), uses);
                }
                for register in float_registers.iter() {
                    if !SemanticExpression::is_float_register_hole(&Arc::new(register.clone())) {
                        Self::count_uses_expression(&Arc::new(register.clone()), uses);
                    }
                }
            }
            SemanticExpressionKind::Lambda {
                body,
                graph,
                structured_body,
                ..
            } => {
                if let Some(structured_body) = structured_body
                    && graph.is_none()
                    && body.is_empty()
                {
                    for item in StructuredExpressionWalk::all(structured_body) {
                        if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                            *uses.entry(*id).or_insert(0) += 1;
                        }
                    }
                } else {
                    for inner_statement in expression.body_statements() {
                        Self::count_uses_statement(inner_statement, uses);
                    }
                }
            }
            SemanticExpressionKind::Await { expression: inner } => {
                Self::count_uses_expression(inner, uses);
            }
            _ => {}
        }
    }

    fn operands(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => vec![value.clone()],
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => vec![value.clone()],
            SemanticStatementKind::Throw { value, .. } => vec![value.clone()],
            SemanticStatementKind::ConditionalBranch { condition, .. } => vec![condition.clone()],
            SemanticStatementKind::IndirectBranch { target } => vec![target.clone()],
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .map(|argument| Arc::new(argument.clone()))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// 效果可能不止于读的表达式：调用、分配、await、未建模的 intrinsic。
    /// 转换运算符和 metadata 槽只产生新值，不算写。
    pub fn writes(expression: &Arc<SemanticExpression>, pure_value_construction: bool) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| Self::writes_node(item, pure_value_construction))
    }

    fn writes_node(node: &Arc<SemanticExpression>, pure_value_construction: bool) -> bool {
        match &node.kind {
            SemanticExpressionKind::NewObject { .. }
                if pure_value_construction && KnownPureCalls::is_pure_new_object(node) =>
            {
                false
            }
            SemanticExpressionKind::Call {
                inlined_accessor, ..
            } => {
                !Self::is_non_writing_conversion_operator(node)
                    && *inlined_accessor != InlinedAccessorKind::Getter
                    && !KnownPureCalls::is_pure(node)
                    && !KnownPureCalls::is_pure_value_query(node)
                    && !KnownPureCalls::is_read_only(node)
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "++" | "--") =>
            {
                true
            }
            SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::StackAlloc { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref() != "Default"
                    && !Self::is_metadata_slot(name)
                    && !Self::is_conversion_name(name)
                    && !Self::is_register_lane_operation(name)
                    && !Self::is_select(name)
            }
            _ => false,
        }
    }

    /// 选择本身只在已经算好的值里挑一个：不读写内存、没有副作用。
    pub fn is_select(name: &str) -> bool {
        matches!(name, "ssa.select" | "cselect")
    }

    /// 求值会写 / 有副作用（真调用、分配、会写的内建）。
    pub fn has_side_effects(expression: &Arc<SemanticExpression>) -> bool {
        Self::writes(expression, false)
    }

    /// 求值不会抛、没有副作用的值。
    pub fn cannot_throw(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                (!matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    || Self::positive_divisor(right))
                    && Self::cannot_throw(left)
                    && Self::cannot_throw(right)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } => {
                !matches!(
                    operator.as_ref(),
                    "unbox" | "++" | "--" | "deref" | "checked_cast"
                ) && (operator.as_ref() != "cast"
                    || matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    ))
                    && matches!(
                        operand.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    )
                    && Self::cannot_throw(operand)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default"
                || Self::is_select(name)
                || Self::is_register_value_operation(name)
                || Self::is_metadata_slot(name) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::cannot_throw(argument))
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                Self::is_stack_value(receiver)
                    || matches!(
                        receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                    || ManagedAliasing::projected_value(expression)
                        .is_some_and(|projected| Self::cannot_throw(&projected))
            }
            SemanticExpressionKind::Field { .. }
                if KnownPureCalls::is_constant_field(expression) =>
            {
                true
            }
            SemanticExpressionKind::Call { arguments, .. }
                if KnownPureCalls::cannot_throw(expression) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::cannot_throw(argument))
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                ..
            } if KnownPureCalls::is_pure_value_query(expression) => {
                Self::cannot_throw(receiver)
                    && arguments
                        .iter()
                        .all(|argument| Self::cannot_throw(argument))
            }
            _ => false,
        }
    }

    /// 整数除法 / 取余只在除数为 0 或有符号的 MinValue / -1 时抛。
    fn positive_divisor(divisor: &SemanticExpression) -> bool {
        match SemanticConstants::try_int64(divisor) {
            Some(value) => (1..=i32::MAX as i64).contains(&value),
            None => false,
        }
    }

    /// 只在寄存器之间搬移 / 广播的内建。
    fn is_register_value_operation(name: &str) -> bool {
        Self::is_register_lane_operation(name) || matches!(name, "arm64.lane_splat" | "arm64.dup")
    }

    /// 栈上的值类型：值类型局部、按值传入的值类型形参，及它们的值类型字段。
    fn is_stack_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                *index >= 0
                    && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                    && !is_by_ref_parameter(expression)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                    && Self::is_stack_value(receiver)
            }
            _ => false,
        }
    }

    /// 两个通用寄存器装着的 9–16 字节值上取 / 放一个 8 字节字。
    fn is_register_lane_operation(name: &str) -> bool {
        name == REGISTER_LANES_LOAD || name == REGISTER_LANES_INSERT
    }

    /// `new T(无副作用实参)` 是新鲜对象。
    fn is_fresh_allocation(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::NewObject { arguments, .. } => {
                (KnownPureCalls::is_pure_new_object(expression)
                    || Self::is_delegate_construction(expression))
                    && (arguments.is_empty()
                        || arguments.iter().all(|item| {
                            !Self::writes(&Arc::new(item.clone()), false)
                                && Self::cannot_throw(item)
                        }))
            }
            SemanticExpressionKind::NewArray { .. } => expression
                .lengths()
                .iter()
                .chain(expression_operands_elements(expression).iter())
                .all(|item| !Self::writes(item, false) && Self::cannot_throw(item)),
            _ => false,
        }
    }

    fn is_delegate_construction(expression: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let name = &object_type.name;
        let bare = match name.find('`') {
            Some(tick) => &name[..tick],
            None => name.as_ref(),
        };
        arguments
            .iter()
            .any(|arg| matches!(arg.kind, SemanticExpressionKind::Lambda { .. }))
            || (arguments.len() == 2
                && matches!(
                    arguments[1].kind,
                    SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
                && matches!(&arguments[1].kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.method:")))
            || matches!(
                bare,
                "Action"
                    | "Func"
                    | "Predicate"
                    | "Comparison"
                    | "Converter"
                    | "EventHandler"
                    | "UnityAction"
                    | "TweenCallback"
                    | "WaitCallback"
                    | "ThreadStart"
                    | "ParameterizedThreadStart"
                    | "TimerCallback"
                    | "AsyncCallback"
            )
    }

    /// 白名单已知不写托管内存的 BCL / Unity 转换运算符与值类型包装转换。
    fn is_non_writing_conversion_operator(call: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name = method
            .as_ref()
            .map(|method| method.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        let dot = name.rfind('.');
        let simple = match dot {
            Some(index) => &name[index + 1..],
            None => name,
        };
        if matches!(
            simple,
            "int_convert" | "uint_convert" | "float_convert" | "abi.return_cast"
        ) {
            return true;
        }

        let Some(method) = method else {
            return false;
        };
        if !matches!(
            simple,
            "op_Implicit" | "op_Explicit" | "op_CheckedExplicit" | "op_UncheckedExplicit"
        ) {
            return false;
        }

        let owner = &method.declaring_type;
        let owner_namespace = owner.namespace.as_ref();
        let owner_name = owner.name.as_ref();
        if (owner_namespace == "UnityEngine"
            && matches!(
                owner_name,
                "Vector2"
                    | "Vector3"
                    | "Vector4"
                    | "Color"
                    | "Color32"
                    | "Vector2Int"
                    | "Vector3Int"
                    | "LayerMask"
                    | "Object"
            ))
            || (owner_namespace == "System"
                && matches!(
                    owner_name,
                    "Decimal"
                        | "IntPtr"
                        | "UIntPtr"
                        | "Index"
                        | "Range"
                        | "Half"
                        | "Int128"
                        | "UInt128"
                ))
        {
            return true;
        }

        // 值类型包装与基元或值类型之间的单实参转换运算符：只做按值解码/封装。
        receiver.is_none()
            && arguments.len() == 1
            && matches!(
                call.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
            && (matches!(call.ty, TypeConstraint::ManagedValue { .. })
                || matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. }))
    }

    fn is_conversion_name(name: &str) -> bool {
        let dot = name.rfind('.');
        let simple = match dot {
            Some(index) => &name[index + 1..],
            None => name,
        };
        matches!(
            simple,
            "int_convert" | "uint_convert" | "float_convert" | "abi.return_cast"
        )
    }

    fn is_metadata_slot(name: &str) -> bool {
        name.starts_with("metadata.method:")
            || name.starts_with("metadata.type:")
            || name.starts_with("typeof:")
            || name == "runtime.methodinfo"
    }

    /// 会碰到堆或非托管内存的表达式。
    fn touches(expression: &Arc<SemanticExpression>, pure_value_construction: bool) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                        | SemanticExpressionKind::Await { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Dereference { .. }
                        | SemanticExpressionKind::StackAlloc { .. }
                ) || (matches!(item.kind, SemanticExpressionKind::Field { .. })
                    && ManagedAliasing::projected_value(item).is_none())
                    || (matches!(item.kind, SemanticExpressionKind::NewObject { .. })
                        && !(pure_value_construction && KnownPureCalls::is_pure_new_object(item)))
                    || (matches!(item.kind, SemanticExpressionKind::Call { .. })
                        && !KnownPureCalls::is_pure(item)
                        && !KnownPureCalls::is_pure_value_query(item))
                    || (matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() != "Default"
                        && !Self::is_register_lane_operation(name)
                        && !Self::is_select(name)))
            })
    }
}

fn expression_operands_elements(
    expression: &Arc<SemanticExpression>,
) -> Vec<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::NewArray { elements, .. } => elements
            .iter()
            .map(|element| Arc::new(element.clone()))
            .collect(),
        _ => Vec::new(),
    }
}

/// NOTE(port): C# `ByRefParameterAccessFolding.IsByRef(parameter)`（F2 deferred，
// 按 C# 签名引用：`is_by_ref(&SemanticExpression)`）。
fn is_by_ref_parameter(expression: &SemanticExpression) -> bool {
    super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref(expression)
}

/// NOTE(port): C# `ByRefParameterAccessFolding.IsByRefExpression(expression)`（F2 deferred）。
#[allow(dead_code)]
fn is_by_ref_expression(expression: &SemanticExpression) -> bool {
    super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref_expression(
        expression,
    )
}

/// NOTE(port): C# `FrameVariableRecovery.IsFrameVariable(local)`（F2 deferred）。
fn is_frame_variable(expression: &SemanticExpression) -> bool {
    FrameVariableRecovery::is_frame_variable(expression)
}

/// NOTE(port): C# `ByRefFieldAddressFolding.IsReadOnlyInstanceMethod(call)`（F2 deferred）。
fn is_read_only_instance_method(call: &SemanticExpression) -> bool {
    ByRefFieldAddressFolding::is_read_only_instance_method(call)
}

struct LeftmostWalker {
    local_id: i32,
    value: Arc<SemanticExpression>,
    pure_value_construction: bool,
    value_writes: bool,
    value_touches: bool,
    value_variables: HashSet<String>,
    blocked: bool,
    done: bool,
}

impl LeftmostWalker {
    fn new(local_id: i32, value: Arc<SemanticExpression>, pure_value_construction: bool) -> Self {
        let value_writes = SemanticSubstitution::writes(&value, pure_value_construction);
        let value_touches = SemanticSubstitution::touches(&value, pure_value_construction);
        let value_variables: HashSet<String> = SemanticExpressionWalk::all(Some(&value))
            .iter()
            .filter_map(|item| Self::variable(item))
            .collect();
        Self {
            local_id,
            value,
            pure_value_construction,
            value_writes,
            value_touches,
            value_variables,
            blocked: false,
            done: false,
        }
    }

    fn is_default_value(&self) -> bool {
        matches!(&self.value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
    }

    /// 这次调用把被代的局部交给 ref / out 形参（被调方会往里写）；in 形参只读，不算。
    fn passes_by_reference(&self, call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        !parameter_types.is_empty()
            && arguments.iter().enumerate().any(|(index, argument)| {
                matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local_id)
                    && index < parameter_types.len()
                    && matches!(&parameter_types[index], TypeConstraint::ManagedByRef { direction, .. } if *direction != ByRefDirection::In)
            })
    }

    /// 按引用交出的那颗局部是栈格恢复出的变量。
    fn passes_frame_variable(&self, call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        !parameter_types.is_empty()
            && arguments.iter().enumerate().any(|(index, argument)| {
                matches!(&argument.kind, SemanticExpressionKind::Local { .. } if is_frame_variable(argument))
                    && matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local_id)
                    && index < parameter_types.len()
                    && matches!(&parameter_types[index], TypeConstraint::ManagedByRef { direction, .. } if *direction != ByRefDirection::In)
            })
    }

    /// 存储所在的栈上变量（局部 L、形参 P，可经值类型字段往下）；在堆上或认不出时为 None。
    fn variable(storage: &SemanticExpression) -> Option<String> {
        let mut current: &SemanticExpression = storage;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                    current = receiver;
                }
                _ => break,
            }
        }

        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
            _ => None,
        }
    }

    fn is_storage(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        )
    }

    /// 按 C# 赋值求值顺序遍历赋值目标的寻址子式（不把目标位置本身当读）。
    fn visit_target_address(
        &mut self,
        target: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if self.done || self.blocked {
            return target.clone();
        }

        if self.value_writes && self.value_mutates_any_target_variable(target) {
            self.blocked = true;
            return target.clone();
        }

        match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let new_receiver = if matches!(receiver.kind, SemanticExpressionKind::Field { .. })
                    && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    || matches!(receiver.kind, SemanticExpressionKind::ArrayElement { .. })
                        && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                {
                    self.visit_target_address(receiver)
                } else {
                    self.visit(receiver)
                };
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(new_receiver),
                        is_static: *is_static,
                    },
                    ty: target.ty.clone(),
                    evidence: target.evidence.clone(),
                })
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = self.visit(array);
                let new_index = self.visit(index);
                let new_second = second.as_ref().map(|trailing| self.visit(trailing));
                let new_extra = self.visit_all(extra_indices);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: new_array,
                        index: new_index,
                        second: new_second,
                        extra_indices: new_extra,
                    },
                    ty: target.ty.clone(),
                    evidence: target.evidence.clone(),
                })
            }
            SemanticExpressionKind::Dereference { pointer } => {
                let new_pointer = self.visit(pointer);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Dereference {
                        pointer: new_pointer,
                    },
                    ty: target.ty.clone(),
                    evidence: target.evidence.clone(),
                })
            }
            _ => target.clone(),
        }
    }

    fn value_mutates_any_target_variable(&self, target: &Arc<SemanticExpression>) -> bool {
        let mut address_subexpressions: Vec<Arc<SemanticExpression>> = Vec::new();
        match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                address_subexpressions.extend(SemanticExpressionWalk::all(Some(receiver)));
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                address_subexpressions.extend(SemanticExpressionWalk::all(Some(array)));
                address_subexpressions.extend(SemanticExpressionWalk::all(Some(index)));
                if let Some(second) = second {
                    address_subexpressions.extend(SemanticExpressionWalk::all(Some(second)));
                }
                for extra in extra_indices.iter() {
                    address_subexpressions
                        .extend(SemanticExpressionWalk::all(Some(&Arc::new(extra.clone()))));
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                address_subexpressions.extend(SemanticExpressionWalk::all(Some(pointer)));
            }
            _ => {}
        }

        for node in &address_subexpressions {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && structured_local_writes::writes_expression(&self.value, *id)
            {
                return true;
            }

            if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
                let parameter_index = *index;
                let statement = SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: self.value.clone(),
                    },
                    evidence: self.value.evidence.clone(),
                };
                if structured_local_writes::writes_statement(
                    &statement,
                    &|expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter_index),
                ) {
                    return true;
                }
            }
        }

        false
    }

    fn visit(&mut self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if self.done || self.blocked {
            return expression.clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if *id == self.local_id => {
                self.done = true;
                self.value.clone()
            }
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Unknown { .. } => expression.clone(),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                let new_left = self.visit(left);
                if self.done || self.blocked {
                    return with_binary(expression, operator, new_left, right.clone());
                }

                // 短路运算右边仅在左边无法决定结果时求值。
                if (self.value_writes || !SemanticSubstitution::cannot_throw(&self.value))
                    && self.mentions(right)
                {
                    self.blocked = true;
                    return with_binary(expression, operator, new_left, right.clone());
                }

                let new_right = self.visit(right);
                with_binary(expression, operator, new_left, new_right)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = self.visit(left);
                let new_right = self.visit(right);
                with_binary(expression, operator, new_left, new_right)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = self.visit(operand);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: new_operand,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Call { .. } => self.visit_call(expression),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
                let visited = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                let on_stack = receiver.as_ref().is_some_and(|owner| Self::on_stack(owner));
                if !on_stack && ManagedAliasing::projected_value(expression).is_none() {
                    self.crossed_read();
                }
                visited
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                // 数组基址不写且不受被代入值改写目标影响时，先走下标。
                let rewritten = if !SemanticSubstitution::writes(array, false)
                    && !(self.value_writes && self.value_mutates_any_target_variable(expression))
                {
                    let new_index = self.visit(index);
                    let new_second = second.as_ref().map(|trailing| self.visit(trailing));
                    let new_extra = self.visit_all(extra_indices);
                    let new_array = self.visit(array);
                    SemanticExpressionKind::ArrayElement {
                        array: new_array,
                        index: new_index,
                        second: new_second,
                        extra_indices: new_extra,
                    }
                } else {
                    let new_array = self.visit(array);
                    let new_index = self.visit(index);
                    let new_second = second.as_ref().map(|trailing| self.visit(trailing));
                    let new_extra = self.visit_all(extra_indices);
                    SemanticExpressionKind::ArrayElement {
                        array: new_array,
                        index: new_index,
                        second: new_second,
                        extra_indices: new_extra,
                    }
                };
                let visited = Arc::new(SemanticExpression {
                    kind: rewritten,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                self.crossed_read();
                visited
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = self.visit_all(arguments);
                let visited = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: new_arguments.clone(),
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                if !(self.pure_value_construction && KnownPureCalls::is_pure_new_object(expression))
                {
                    self.crossed_write();
                }
                self.crossed_variable_write(&new_arguments, parameter_types, None);
                visited
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                // C# 先求各维长度、再分配，初始化器的元素按下标序在分配之后求值。
                let new_length = self.visit(length);
                let new_extra = self.visit_all(extra_lengths);
                self.crossed_write();
                let new_elements = self.visit_all(elements);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewArray {
                        element_type: element_type.clone(),
                        length: new_length,
                        extra_lengths: new_extra,
                        elements: new_elements,
                        raw_byte_elements: raw_byte_elements.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_register_lane_operation(name) => {
                let new_arguments = self.visit_all(arguments);
                with_intrinsic_arguments(expression, new_arguments)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) && arguments.len() == 3 => {
                self.visit_select(expression)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments = self.visit_all(arguments);
                let visited = with_intrinsic_arguments(expression, new_arguments);
                self.crossed_write();
                visited
            }
            SemanticExpressionKind::Lambda { .. } if Self::time_invariant(&self.value) => {
                let SemanticExpressionKind::Lambda {
                    delegate_type,
                    parameters,
                    body,
                    graph,
                    type_parameters,
                    structured_body,
                } = &expression.kind
                else {
                    unreachable!()
                };
                let new_body = self.visit_lambda_body(body);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: new_body,
                        graph: graph.clone(),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Lambda { .. } => expression.clone(),
            SemanticExpressionKind::Await { expression: inner } => {
                let new_inner = self.visit(inner);
                let visited = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Await {
                        expression: new_inner,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                self.crossed_write();
                visited
            }
            _ => {
                self.blocked = true;
                expression.clone()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_call(&mut self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &expression.kind
        else {
            return expression.clone();
        };

        let rebuild = |receiver: Option<Arc<SemanticExpression>>,
                       arguments: Arc<[SemanticExpression]>|
         -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver,
                    arguments,
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: structure_return.clone(),
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: hidden_method_info.clone(),
                    runtime_method_stack_offset: *runtime_method_stack_offset,
                    generic_arguments_proven: *generic_arguments_proven,
                    instance_value_return: instance_value_return.clone(),
                    usage_instance: usage_instance.clone(),
                    receiver_read: *receiver_read,
                    limited_argument: *limited_argument,
                    is_fully_shared_callee: *is_fully_shared_callee,
                    shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        };

        // 按引用的形参：被代入的值不是存储时不代（例外：栈格恢复出的变量）。
        if self.passes_by_reference(expression)
            && (!Self::is_storage(&self.value) || self.passes_frame_variable(expression))
        {
            self.blocked = true;
            return expression.clone();
        }

        // 栈上值类型的纯取值访问器：任何调用都改不到它。
        if InlinedAccessorPurity::is_pure_load(expression)
            && receiver
                .as_ref()
                .is_some_and(|receiver| Self::on_stack(receiver))
        {
            let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
            return rebuild(new_receiver, arguments.clone());
        }

        // 内联访问器折回的取值在二进制里只是一次堆上的字段读。
        if InlinedAccessorPurity::is_pure_load(expression) {
            let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
            let visited = rebuild(new_receiver, arguments.clone());
            self.crossed_read();
            return visited;
        }

        // 按契约无副作用的库函数：只求值实参。
        if KnownPureCalls::is_pure(expression) {
            let new_arguments = self.visit_all(arguments);
            return rebuild(receiver.clone(), new_arguments);
        }

        // 值类型纯查询：只求值接收者与实参。
        if KnownPureCalls::is_pure_value_query(expression) {
            let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
            let new_arguments = self.visit_all(arguments);
            return rebuild(new_receiver, new_arguments);
        }

        // 值类型的实例方法改到元素本身时不代（存储值 + 非基元 + 非 Getter + 非只读方法）。
        if let Some(receiver_expr) = receiver
            && matches!(&receiver_expr.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local_id)
            && matches!(receiver_expr.ty, TypeConstraint::ManagedValue { .. })
            && (Self::is_storage(&self.value)
                || matches!(&self.value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"))
            && !IndirectResultAbi::is_primitive(&receiver_expr.ty)
            && *inlined_accessor != InlinedAccessorKind::Getter
            && !is_read_only_instance_method(expression)
        {
            self.blocked = true;
            return expression.clone();
        }

        // 只读的引擎调用不写托管内存：越过它只算越过一次读。
        if KnownPureCalls::is_read_only(expression) {
            let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
            let new_arguments = self.visit_all(arguments);
            let visited = rebuild(new_receiver, new_arguments);
            self.crossed_read();
            return visited;
        }

        // 一般调用：C# 先求值接收者再求值实参；新鲜分配的值例外（先实参）。
        let receiver_allows_arguments_first = receiver.is_none()
            || matches!(
                &receiver.as_ref().unwrap().kind,
                SemanticExpressionKind::Field {
                    is_static: true,
                    ..
                }
            )
            || (SemanticSubstitution::cannot_throw(receiver.as_ref().unwrap())
                && !SemanticSubstitution::writes(receiver.as_ref().unwrap(), false));
        let (new_receiver, new_arguments) =
            if SemanticSubstitution::is_fresh_allocation(&self.value)
                && (receiver.is_none() || receiver_allows_arguments_first)
            {
                let new_arguments = self.visit_all(arguments);
                let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
                (new_receiver, new_arguments)
            } else {
                let new_receiver = receiver.as_ref().map(|receiver| self.visit(receiver));
                let new_arguments = self.visit_all(arguments);
                (new_receiver, new_arguments)
            };
        let visited = rebuild(new_receiver, new_arguments.clone());
        self.crossed_write();
        self.crossed_variable_write(&new_arguments, parameter_types, Some(expression));
        visited
    }

    /// 栈上的值类型：值类型局部、按值传入的值类型形参，以及它们的（嵌套）值类型字段。
    fn on_stack(expression: &SemanticExpression) -> bool {
        SemanticSubstitution::is_stack_value(expression)
    }

    /// 选择 `c ? a : b`：先求条件，两臂只求被选中的那一臂。
    fn visit_select(&mut self, select: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind else {
            return select.clone();
        };
        let condition_arg = Arc::new(arguments[0].clone());
        let condition = self.visit(&condition_arg);
        if self.done || self.blocked {
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            new_arguments[0] = (*condition).clone();
            return with_intrinsic_arguments(select, Arc::from(new_arguments));
        }

        let true_arg = Arc::new(arguments[1].clone());
        let false_arg = Arc::new(arguments[2].clone());
        if !SemanticSubstitution::cannot_throw(&self.value)
            && (self.mentions(&true_arg) || self.mentions(&false_arg))
        {
            self.blocked = true;
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            new_arguments[0] = (*condition).clone();
            return with_intrinsic_arguments(select, Arc::from(new_arguments));
        }

        let new_true = self.visit(&true_arg);
        let new_false = self.visit(&false_arg);
        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        new_arguments[0] = (*condition).clone();
        new_arguments[1] = (*new_true).clone();
        new_arguments[2] = (*new_false).clone();
        with_intrinsic_arguments(select, Arc::from(new_arguments))
    }

    fn mentions(&self, expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == self.local_id)
        })
    }

    /// 目标还没找到，说明代入要跨过刚刚这次读。
    fn crossed_read(&mut self) {
        self.blocked |= !self.done && self.value_writes;
    }

    /// 跨过的是一次可能改写状态的求值。
    fn crossed_write(&mut self) {
        self.blocked |= !self.done && self.value_touches;
    }

    /// 越过的调用 / 构造可能改写被代入的值读的局部 / 形参。
    fn crossed_variable_write(
        &mut self,
        arguments: &Arc<[SemanticExpression]>,
        parameters: &Arc<[TypeConstraint]>,
        call: Option<&SemanticExpression>,
    ) {
        let read = |expression: &SemanticExpression| -> bool {
            Self::variable(expression)
                .is_some_and(|variable| self.value_variables.contains(&variable))
        };

        for (index, argument) in arguments.iter().enumerate() {
            let known = !parameters.is_empty()
                && index < parameters.len()
                && !matches!(parameters[index], TypeConstraint::Unknown { .. });
            if read(argument)
                && (if known {
                    matches!(&parameters[index], TypeConstraint::ManagedByRef { direction, .. } if *direction != ByRefDirection::In)
                } else {
                    matches!(argument.ty, TypeConstraint::ManagedValue { .. })
                })
            {
                self.blocked = true;
                return;
            }
        }

        if let Some(call) = call
            && let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } = &call.kind
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            && read(receiver)
            && !is_read_only_instance_method(call)
        {
            self.blocked = true;
        }
    }

    fn visit_all(&mut self, items: &Arc<[SemanticExpression]>) -> Arc<[SemanticExpression]> {
        if items.is_empty() {
            return items.clone();
        }

        let mut builder: Vec<SemanticExpression> = items.to_vec();
        for index in 0..builder.len() {
            let item = Arc::new(builder[index].clone());
            builder[index] = (*self.visit(&item)).clone();
        }
        Arc::from(builder)
    }

    fn time_invariant(candidate: &SemanticExpression) -> bool {
        matches!(candidate.kind, SemanticExpressionKind::Constant { .. })
            || matches!(
                candidate.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            )
            || matches!(&candidate.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
    }

    fn visit_lambda_body(&mut self, body: &Arc<[SemanticStatement]>) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }

        let mut builder: Vec<SemanticStatement> = body.to_vec();
        for index in 0..builder.len() {
            let statement = &builder[index];
            builder[index] = match &statement.kind {
                SemanticStatementKind::Expression { value } => {
                    let visited = self.visit(value);
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: visited },
                        evidence: statement.evidence.clone(),
                    }
                }
                SemanticStatementKind::Return {
                    value: Some(value), ..
                } => {
                    let visited = self.visit(value);
                    SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(visited),
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
                SemanticStatementKind::Assign { target, value } => {
                    let new_target = self.visit(target);
                    let new_value = self.visit(value);
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: new_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
                SemanticStatementKind::Throw {
                    value,
                    runtime_raised,
                    is_rethrow,
                } => {
                    let visited = self.visit(value);
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: visited,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
                _ => builder[index].clone(),
            };
        }

        Arc::from(builder)
    }
}

fn with_binary(
    expression: &Arc<SemanticExpression>,
    operator: &Arc<str>,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left,
            right,
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

fn with_intrinsic_arguments(
    expression: &Arc<SemanticExpression>,
    arguments: Arc<[SemanticExpression]>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        access,
        is_slot_address,
        access_width,
        structure_return,
        calls_resolved_method,
        float_registers,
        argument_registers,
        usage_method,
        usage_field,
        ..
    } = &expression.kind
    else {
        return expression.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments,
            access: access.clone(),
            is_slot_address: *is_slot_address,
            access_width: *access_width,
            structure_return: structure_return.clone(),
            calls_resolved_method: *calls_resolved_method,
            float_registers: float_registers.clone(),
            argument_registers: argument_registers.clone(),
            usage_method: usage_method.clone(),
            usage_field: usage_field.clone(),
        },
        ty: expression.ty.clone(),
        evidence: expression.evidence.clone(),
    })
}

/// NOTE(port): `StructuredLocalWrites`（Structuring 层）在此以本地镜像承担
/// `Writes(SemanticExpression, int)` 与 `Writes(SemanticStatement, Func<,>)` 两个重载
/// 及其私有辅助（`Rooted`/`Passes`/`MutatesOrPassesByAddress`/`PassedByAddress`），
/// 逻辑逐行对应 C# `Structuring/StructuredLocalWrites.cs`；Structuring 波次落地后应改引。
mod structured_local_writes {
    use std::sync::Arc;

    use khymics_core::ir::{
        SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
        SemanticStatementKind, StructuredStatement, TypeConstraint,
    };

    use super::{SemanticSubstitution, is_read_only_instance_method};

    pub fn writes_expression(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        passes(
            expression,
            &|expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Local { id: local, .. } if *local == id),
        )
    }

    pub fn writes_statement(
        statement: &SemanticStatement,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                rooted(target, same) || passes(target, same) || passes(value, same)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| {
                    rooted(argument, same) || passes(&Arc::new(argument.clone()), same)
                })
            }
            _ => SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expression| mutates_or_passes_by_address(expression, same)),
        }
    }

    fn writes_structured(
        statement: &StructuredStatement,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                writes_statement(statement, same)
            }
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| writes_structured(item, same)),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                passes(condition, same)
                    || writes_structured(then, same)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| writes_structured(otherwise, same))
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => passes(condition, same) || writes_structured(body, same),
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                writes_statement(initializer, same)
                    || (!extra_initializers.is_empty()
                        && extra_initializers
                            .iter()
                            .any(|extra| writes_statement(extra, same)))
                    || passes(condition, same)
                    || writes_statement(iterator, same)
                    || (!extra_iterators.is_empty()
                        && extra_iterators
                            .iter()
                            .any(|extra| writes_statement(extra, same)))
                    || writes_structured(body, same)
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                item.as_ref().is_some_and(|item| same(item))
                    || passes(collection, same)
                    || writes_structured(body, same)
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                same(resource)
                    || passes(initializer, same)
                    || writes_structured(body, same)
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                passes(selector, same)
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        writes_structured(body, same)
                    })
                    || writes_structured(default, same)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                exception
                    .as_ref()
                    .is_some_and(|caught| same(caught))
                    || writes_structured(body, same)
                    || writes_structured(handler, same)
                    || (!catches.is_empty()
                        && catches.iter().any(|clause| {
                            clause
                                .exception
                                .as_ref()
                                .is_some_and(|caught| same(caught))
                                || clause
                                    .filter
                                    .as_ref()
                                    .is_some_and(|filter| passes(filter, same))
                                || writes_structured(&clause.body, same)
                        }))
                    || finally
                        .as_ref()
                        .is_some_and(|fin| writes_structured(fin, same))
            }
            _ => false,
        }
    }

    fn rooted(target: &SemanticExpression, same: &dyn Fn(&SemanticExpression) -> bool) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                same(target)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
            ) =>
            {
                rooted(receiver, same)
            }
            SemanticExpressionKind::Dereference { pointer } => match &pointer.kind {
                SemanticExpressionKind::AddressOf { target: inner } => rooted(inner, same),
                _ => false,
            },
            _ => false,
        }
    }

    fn passes(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|item| mutates_or_passes_by_address(item, same))
    }

    fn mutates_or_passes_by_address(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "++" | "--" | "post++" | "post--" | "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
            ) && rooted(operand, same) =>
            {
                return true;
            }
            SemanticExpressionKind::AddressOf { target } if rooted(target, same) => {
                return true;
            }
            SemanticExpressionKind::Lambda { structured_body, .. } => {
                // C#：有 `StructuredBody` 时按结构化体查写；否则查 `BodyStatements`。
                let writes = match structured_body.as_deref() {
                    Some(structured) => writes_structured(structured, same),
                    None => expression
                        .body_statements()
                        .iter()
                        .any(|inner| writes_statement(inner, same)),
                };
                if writes {
                    return true;
                }
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::Unknown { .. }
            ) && rooted(receiver, same)
                && !is_read_only_instance_method(expression) =>
            {
                return true;
            }
            _ => {}
        }

        passed_by_address(expression, same)
    }

    fn passed_by_address(
        expression: &Arc<SemanticExpression>,
        same: &dyn Fn(&SemanticExpression) -> bool,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && (SemanticSubstitution::is_select(name)
                || matches!(
                    name.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "float_convert"
                        | "abi.return_cast"
                        | "Default"
                ))
        {
            return false;
        }

        let (arguments_empty, arguments, parameters): (
            bool,
            Vec<Arc<SemanticExpression>>,
            Arc<[TypeConstraint]>,
        ) = match &expression.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                parameter_types.clone(),
            ),
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                parameter_types.clone(),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => (
                arguments.is_empty(),
                arguments
                    .iter()
                    .map(|argument| Arc::new(argument.clone()))
                    .collect(),
                Arc::from(Vec::<TypeConstraint>::new()),
            ),
            _ => (true, Vec::new(), Arc::from(Vec::<TypeConstraint>::new())),
        };
        if arguments_empty {
            return false;
        }

        for (index, argument) in arguments.iter().enumerate() {
            if !rooted(argument, same) {
                continue;
            }

            // 形参类型已知时按它：只有 ref / out / in 是按地址；不知道时值类型或 byref 实参保守按会写算。
            let known = !parameters.is_empty()
                && index < parameters.len()
                && !matches!(parameters[index], TypeConstraint::Unknown { .. });
            if if known {
                matches!(parameters[index], TypeConstraint::ManagedByRef { .. })
            } else {
                matches!(
                    argument.ty,
                    TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
                )
            } {
                return true;
            }
        }

        false
    }
}
